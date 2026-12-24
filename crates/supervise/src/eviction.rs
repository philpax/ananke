//! [`RunLoop`]'s eviction: picking victims when the packer can't lay a service
//! down against the current allocation table, claiming the memory they will
//! leave, and the "yield to an active non-persistent peer" rule that keeps the
//! persistent watcher from sniping a peer mid-load.
//!
//! Planning and draining are separate steps. A plan is made against a copy of
//! the table and drains nobody; [`RunLoop::claim_memory`] checks it again and
//! pledges the memory under one hold of the table lock; only then do the
//! victims drain. The claim takes over its victims' pledges, so what they
//! release is spoken for, by a victim's own next start or anyone else's. The
//! table asks for the larger of a claim and its victims, not for both, so a
//! start that fits beside either need not wait. Manual reservations evict the
//! same way; [`crate::claim`] is the part they share.
//!
//! Pledges are all that passes from a victim to a claim. A victim using more
//! than it pledged can therefore cause a start to be refused, for want of free
//! memory, that would fit after the drain.
//!
//! A start with a claim is still `Idle`, and waits in place for its victims.
//! No start may drain one: the two could each be waiting for the other, and
//! neither reads its mailbox while it waits.

use std::{collections::BTreeMap, time::Duration};

use ananke_allocator::{
    AllocationTable,
    eviction::{EvictionCandidate, after_eviction, plan_eviction, plan_fixed_eviction},
};
use ananke_config::{
    DeviceSlot,
    manager::PortInUse,
    validate::{DEFAULT_SERVICE_PRIORITY, Lifecycle, ServiceConfig},
};
use ananke_devices::DeviceSnapshot;
use smol_str::SmolStr;
use tracing::{info, warn};

use crate::{
    RunLoop, SupervisorDeps,
    claim::Eviction,
    ensure::{ReservationFailure, RetryPackFailure},
    handle::EnsureSource,
    state::ServiceState,
};

/// How often a start looks whether its port has been left.
const PORT_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Every other service holding a reservation, least recently used first. A
/// request keeps its service busy until `quiet_period` after it ends.
pub fn eviction_candidates(
    exclude: &SmolStr,
    deps: &SupervisorDeps,
    table: &AllocationTable,
    quiet_period: Duration,
) -> Vec<EvictionCandidate> {
    let effective = deps.config.effective();
    let now = tokio::time::Instant::now();
    let mut candidates = Vec::new();
    for (_, handle) in deps.registry.all() {
        if &handle.name == exclude {
            continue;
        }
        let bytes = table
            .get(&handle.name)
            .map(|row| {
                row.values().fold(0u64, |sum, mb| {
                    sum.saturating_add(mb.saturating_mul(1024 * 1024))
                })
            })
            .unwrap_or(0);
        if bytes == 0 {
            continue;
        }
        let svc = effective
            .services
            .iter()
            .find(|svc| svc.name == handle.name);
        let priority = svc.map_or(DEFAULT_SERVICE_PRIORITY, |svc| svc.priority);
        let lifecycle = svc.map_or(Lifecycle::OnDemand, |svc| svc.lifecycle);
        // Dynamic services remain elastic despite long-lived UI connections.
        let dynamic = svc.is_some_and(|svc| {
            matches!(
                svc.allocation_mode,
                ananke_config::AllocationMode::Dynamic { .. }
            )
        });
        // An `Idle` service with a pledge is a start making room for itself,
        // which is no more idle than one that is loading.
        let settled = handle.peek_state() == ServiceState::Running;
        candidates.push(EvictionCandidate {
            name: handle.name.clone(),
            priority,
            lifecycle,
            idle: settled && (dynamic || deps.inflight.is_quiet(&handle.name, quiet_period, now)),
            allocation_bytes: bytes,
        });
    }
    candidates.sort_by_key(|candidate| {
        std::cmp::Reverse(
            deps.activity
                .last(&candidate.name)
                .map(|last| now.saturating_duration_since(last).as_millis())
                .unwrap_or(u128::MAX),
        )
    });
    candidates
}

/// Memory pledged to a start whose victims have not stopped yet.
pub(crate) struct Claim {
    /// The devices as they will be once the victims are gone.
    pub(crate) view: DeviceSnapshot,
    pub(crate) eviction: Eviction,
}

impl RunLoop {
    /// Pledge `want` in the allocation table if it fits once `victims` are
    /// gone, on the devices as `snapshot` shows them. `None` means the plan no
    /// longer holds: the memory went to someone else, or a victim can no
    /// longer be evicted.
    ///
    /// The checks and the insert share one hold of the lock, so of two starts
    /// with the same plan only one can have the memory.
    pub(crate) fn claim_memory(
        &self,
        want: &BTreeMap<DeviceSlot, u64>,
        snapshot: &DeviceSnapshot,
        victims: &[SmolStr],
        source: EnsureSource,
    ) -> Option<Claim> {
        let name = &self.init.identity.name;
        let svc = self.current_svc();
        let mut table = self.deps.allocations.lock();
        let candidates = self.candidates_in(&table, source);
        // A victim may have left on its own since the plan was made.
        let standing = victims.iter().filter(|victim| table.contains_key(*victim));
        for victim in standing.clone() {
            let candidate = candidates.iter().find(|c| c.name == *victim)?;
            if !self.may_evict(candidate, &svc) {
                return None;
            }
        }
        let (view, remaining) = after_eviction(snapshot, &table, victims);
        ananke_allocator::can_fit(want, &view, &remaining, Some(name)).ok()?;
        let eviction = Eviction::announce(&self.deps.registry, name, standing)?;
        eviction.take_over(&mut table, name, want);
        Some(Claim { view, eviction })
    }

    /// Who keeps this start off its port, unless they leave it: as one of the
    /// `victims`, or because they are stopping anyway. Such a start fails
    /// whatever memory it gets, so it must not evict anyone for it.
    pub(crate) fn port_conflict(&mut self, victims: &[SmolStr]) -> Option<PortInUse> {
        let in_use = self
            .port_in_use()
            .filter(|by| !victims.contains(&by.service) && !self.is_stopping(&by.service))?;
        warn!(service = %self.init.identity.name, reason = %in_use, "start refused");
        self.packed_for_spawn = None;
        Some(in_use)
    }

    /// Wait for a service that is stopping to leave this start's port. It may
    /// take longer than the victims, who would have stopped for nothing if the
    /// start failed over it. A drain does end, and waits for no start.
    pub(crate) async fn port_to_be_left(&self) {
        while self
            .port_in_use()
            .is_some_and(|by| self.is_stopping(&by.service))
        {
            tokio::time::sleep(PORT_POLL_INTERVAL).await;
        }
    }

    fn port_in_use(&self) -> Option<PortInUse> {
        let port = self.current_svc().private_port;
        self.deps.config.port_in_use(port)
    }

    /// Whether `name`, which has a child, is on its way out. A reload takes a
    /// service out of the registry before it stops it.
    fn is_stopping(&self, name: &SmolStr) -> bool {
        let handle = self.deps.registry.get(name);
        handle.is_none_or(|handle| handle.is_draining())
    }

    /// Whether this start may drain `candidate`; see the module docs for why
    /// rank alone does not decide it.
    fn may_evict(&self, candidate: &EvictionCandidate, svc: &ServiceConfig) -> bool {
        candidate.is_evictable_by(svc.priority, svc.lifecycle)
            && !self.is_making_room(&candidate.name)
    }

    /// Whether `name`, which has a pledge, is a start waiting for its victims.
    fn is_making_room(&self, name: &SmolStr) -> bool {
        self.deps
            .registry
            .get(name)
            .is_some_and(|handle| handle.peek_state() == ServiceState::Idle)
    }

    /// Whom this start could evict once the evictions under way are over: a
    /// start that is making room can be stopped by then, and whatever is
    /// leaving is gone. `None` if nobody is making room whom it may wait for.
    ///
    /// Such a wait has no time limit, so it is only worth it if a plan with
    /// these candidates succeeds.
    fn evictable_later(
        &self,
        candidates: &[EvictionCandidate],
        svc: &ServiceConfig,
    ) -> Option<Vec<EvictionCandidate>> {
        let waits_for =
            |c: &EvictionCandidate| c.priority <= svc.priority && self.is_making_room(&c.name);
        candidates.iter().find(|c| waits_for(c))?;
        let later = candidates.iter().filter_map(|c| {
            let mut later = c.clone();
            if self.is_leaving(&c.name) {
                later.idle = true;
                later.lifecycle = Lifecycle::OnDemand;
            } else if waits_for(c) {
                later.idle = true;
            } else if !self.may_evict(c, svc) {
                return None;
            }
            Some(later)
        });
        Some(later.collect())
    }

    /// Whether a start placed by the packer could fit once the evictions under
    /// way are over.
    fn eviction_helps(
        &mut self,
        snap: &DeviceSnapshot,
        table: &AllocationTable,
        candidates: &[EvictionCandidate],
        svc: &ServiceConfig,
    ) -> bool {
        self.evictable_later(candidates, svc).is_some_and(|later| {
            plan_eviction(snap, table, &later, svc, |s, t| self.try_pack(s, t)).is_ok()
        })
    }

    /// Work out a reservation that fits `snap` and `table` as they are.
    fn try_pack(
        &mut self,
        snap: &DeviceSnapshot,
        table: &AllocationTable,
    ) -> Result<BTreeMap<DeviceSlot, u64>, ReservationFailure> {
        let want = self.compute_reservation_map(snap, table)?;
        ananke_allocator::can_fit(&want, snap, table, Some(&self.init.identity.name)).map_err(
            |err| {
                ReservationFailure::PackFailed(
                    ananke_allocator::placement::PackError::WeightsDoNotFit {
                        shortfalls: vec![ananke_allocator::placement::DeviceShortfall {
                            device: ananke_devices::DeviceId::from_slot(&err.slot),
                            requested_bytes: err.needed_bytes,
                            available_bytes: err.available_bytes,
                        }],
                    },
                )
            },
        )?;
        Ok(want)
    }

    /// Pack failed against the current allocation table. Walk evictable peers
    /// in least-recently-used order (oldest activity first), adding one at
    /// a time until a strict pack succeeds with bounded reclaim credit. The
    /// minimum number of LRU-first peers we need to drain, no more — a busy
    /// service whose cold peers already cover the demand never gets touched.
    /// Returns the reservation and the victims it depends on, none of which
    /// has been told to leave yet.
    ///
    /// Choosing LRU over "single biggest victim" is deliberate: among idle
    /// peers the disruption cost is near-zero (no one is using them), so
    /// evicting two cold services to preserve one warm one is the right
    /// trade. If the warm service happens to be the one with the most
    /// VRAM, we leave it alone and evict multiple LRU peers to cover the
    /// deficit.
    ///
    /// (Going through `try_eviction_to_fit` here instead wouldn't work:
    /// `collect_eviction_candidates` reads peer state through the mirror,
    /// which is fine, but that helper is sized for the
    /// "fit-but-missing-headroom" case and doesn't re-run the packer after
    /// each eviction; this one does.)
    pub(crate) async fn retry_pack_with_eviction(
        &mut self,
        snap: &ananke_devices::DeviceSnapshot,
        table: &ananke_allocator::AllocationTable,
        source: EnsureSource,
    ) -> Result<
        (
            std::collections::BTreeMap<ananke_config::DeviceSlot, u64>,
            Vec<smol_str::SmolStr>,
        ),
        RetryPackFailure,
    > {
        let candidates = self.collect_eviction_candidates(source).await;
        let svc = self.current_svc();
        let my_priority = svc.priority;

        let ranked: Vec<_> = candidates
            .iter()
            .filter(|candidate| self.may_evict(candidate, &svc))
            .cloned()
            .collect();

        if ranked.is_empty() {
            // No peer is currently evictable. Distinguish two cases so the
            // caller can queue vs reject appropriately:
            //   - there IS a busy peer at our priority or lower, so waiting
            //     for it to idle would make it evictable → `WaitForBusy`
            //     (returning the set of peers to watch so the queue loop
            //     can skip expensive retries while they're all still busy).
            //   - all peers are higher priority, or there are none → hard
            //     reject with the pack reason.
            // A start that is making room is busy only if waiting can help.
            let eviction_helps = self.eviction_helps(snap, table, &candidates, &svc);
            let busy_peers: Vec<smol_str::SmolStr> = candidates
                .iter()
                .filter(|c| !c.idle && c.priority <= my_priority)
                .filter(|c| eviction_helps || !self.is_making_room(&c.name))
                .map(|c| c.name.clone())
                .collect();
            let _ = self.packed_for_spawn.take();
            if !busy_peers.is_empty() {
                info!(
                    service = %self.init.identity.name,
                    busy_peers = ?busy_peers,
                    my_priority,
                    "no evictable candidates yet; waiting for busy peer to idle"
                );
                return Err(RetryPackFailure::WaitForBusy { busy_peers });
            }
            info!(
                service = %self.init.identity.name,
                candidates = candidates.len(),
                my_priority,
                "eviction selection failed: no evictable candidates for placement"
            );
            let reason = self
                .compute_reservation_map(snap, table)
                .err()
                .map(ReservationFailure::message)
                .unwrap_or_else(|| "placement: unknown failure".into());
            return Err(RetryPackFailure::NotPossible(reason));
        }

        let plan = plan_eviction(snap, table, &ranked, &svc, |s, t| self.try_pack(s, t));
        let (want, victims) = match plan {
            Ok(plan) => plan,
            Err(err) => {
                let eviction_helps = self.eviction_helps(snap, table, &candidates, &svc);
                let _ = self.packed_for_spawn.take();
                if eviction_helps {
                    // Any other peer that stands in the way is watched along
                    // with the start that is making room, or the wait would
                    // seem to be for the eviction alone.
                    let busy_peers: Vec<_> = candidates
                        .iter()
                        .filter(|c| !c.idle && c.priority <= my_priority)
                        .filter(|c| !self.may_evict(c, &svc))
                        .map(|c| c.name.clone())
                        .collect();
                    info!(service = %svc.name, ?busy_peers, "waiting for a start that is making room");
                    return Err(RetryPackFailure::WaitForBusy { busy_peers });
                }
                let reason = err.message();
                warn!(service = %svc.name, %reason, "eviction cannot provide enough capacity");
                return Err(RetryPackFailure::NotPossible(reason));
            }
        };

        info!(
            service = %self.init.identity.name,
            evict_count = victims.len(),
            victims = ?victims,
            evictable_considered = ranked.len(),
            "eviction planned (LRU-first minimum victim set)"
        );
        Ok((want, victims))
    }

    /// Pick services to drain so that a reservation of fixed shape fits.
    /// `Ok` carries them, none told to leave yet, and the devices they were
    /// picked against;
    /// `Err(RetryPackFailure::WaitForBusy)` means eviction couldn't pick a
    /// victim right now but a busy same-or-lower-priority peer exists, so
    /// the caller should queue and retry; `Err(RetryPackFailure::NotPossible)`
    /// means no amount of waiting will help.
    pub(crate) async fn try_eviction_to_fit(
        &mut self,
        want: &std::collections::BTreeMap<ananke_config::DeviceSlot, u64>,
        nofit: &ananke_allocator::NoFit,
        source: EnsureSource,
    ) -> Result<(Vec<SmolStr>, DeviceSnapshot), RetryPackFailure> {
        // Matching the check in `handle_idle_ensure` and
        // `retry_queued_ensure`: a background-watcher-driven persistent
        // ensure yields when a non-persistent peer is actively loading or
        // running. User-driven ensures may proceed to eviction.
        if self.should_yield_to_active_nonpersistent(source) {
            info!(
                service = %self.init.identity.name,
                "persistent ensure yielding to active non-persistent peer (post-pack fit)"
            );
            return Err(RetryPackFailure::NotPossible(
                "persistent service yielding to active non-persistent peer".into(),
            ));
        }
        let candidates = self.collect_eviction_candidates(source).await;

        let reservations_now = self.deps.allocations.lock().clone();
        let snapshot = self.deps.snapshot.read().clone();
        let svc = self.current_svc();
        let mut ranked = candidates.clone();
        ranked.retain(|candidate| self.may_evict(candidate, &svc));
        ranked.sort_by(|a, b| {
            b.idle
                .cmp(&a.idle)
                .then(a.priority.cmp(&b.priority))
                .then(a.allocation_bytes.cmp(&b.allocation_bytes))
        });
        let plan = plan_fixed_eviction(&snapshot, &reservations_now, &ranked, &svc, want);
        let to_evict = match plan {
            Ok(victims) if victims.is_empty() => return Ok((victims, snapshot)),
            Ok(victims) => victims,
            Err(_) => Vec::new(),
        };

        if to_evict.is_empty() {
            // Same distinction as `retry_pack_with_eviction`: is there a busy
            // peer we could evict once it idles, or are we genuinely stuck?
            let my_priority = self.current_svc().priority;
            let eviction_helps = self
                .evictable_later(&candidates, &svc)
                .is_some_and(|later| {
                    plan_fixed_eviction(&snapshot, &reservations_now, &later, &svc, want).is_ok()
                });
            let busy_peers: Vec<smol_str::SmolStr> = candidates
                .iter()
                .filter(|c| !c.idle && c.priority <= my_priority)
                .filter(|c| eviction_helps || !self.is_making_room(&c.name))
                .map(|c| c.name.clone())
                .collect();
            let _ = self.packed_for_spawn.take();
            if !busy_peers.is_empty() {
                info!(
                    service = %self.init.identity.name,
                    busy_peers = ?busy_peers,
                    needed_bytes = nofit.needed_bytes,
                    available_bytes = nofit.available_bytes,
                    slot = ?nofit.slot,
                    "no evictable candidates yet; waiting for busy peer to idle"
                );
                return Err(RetryPackFailure::WaitForBusy { busy_peers });
            }
            info!(
                service = %self.init.identity.name,
                candidates = candidates.len(),
                needed_bytes = nofit.needed_bytes,
                available_bytes = nofit.available_bytes,
                slot = ?nofit.slot,
                "eviction selection failed: no evictable candidates cover the deficit"
            );
            return Err(RetryPackFailure::NotPossible(format!("{nofit}")));
        }

        info!(
            service = %self.init.identity.name,
            evict_count = to_evict.len(),
            victims = ?to_evict,
            "eviction planned (fit feasible after drain)"
        );
        Ok((to_evict, snapshot))
    }

    /// Enumerate every other service that currently holds a VRAM reservation
    /// and could plausibly be displaced. Skips self so we don't deadlock
    /// snapshotting our own supervisor, and skips peers with no allocation
    /// — an empty slot in the registry has nothing to give up, so it isn't
    /// an eviction candidate, it's just a registered service that hasn't
    /// started yet.
    pub(crate) async fn collect_eviction_candidates(
        &self,
        source: EnsureSource,
    ) -> Vec<EvictionCandidate> {
        let table = self.deps.allocations.lock().clone();
        self.candidates_in(&table, source)
    }

    /// The candidates `table` holds for this start. One from the background
    /// watcher sees only the peers it may displace, so it does not wait for
    /// one it never could.
    fn candidates_in(
        &self,
        table: &AllocationTable,
        source: EnsureSource,
    ) -> Vec<EvictionCandidate> {
        let name = &self.init.identity.name;
        let mut candidates = eviction_candidates(name, &self.deps, table, Duration::ZERO);
        if source == EnsureSource::BackgroundWatcher {
            let priority = self.current_svc().priority;
            candidates.retain(|candidate| candidate.is_evictable_by_watcher(priority));
        }
        candidates
    }

    /// The "persistent yields to active non-persistent" predicate: this
    /// service is `Persistent` and at least one peer service with
    /// `Lifecycle::OnDemand` is currently in `Starting` or `Running`.
    ///
    /// Callers use this to stand down from an eviction-requiring start
    /// rather than snipe a peer that's in the middle of loading or
    /// running. The persistent watcher will retry on its own cadence
    /// when the pool quiets, so there's no reclamation-deadline pressure.
    pub(crate) fn should_yield_to_active_nonpersistent(&self, source: EnsureSource) -> bool {
        // User-driven requests are allowed to evict idle on-demand peers
        // regardless of their running state; only background watcher re-ensures
        // should stand down when a non-persistent peer is active.
        if source == EnsureSource::UserRequest {
            return false;
        }
        if self.current_svc().lifecycle != ananke_config::Lifecycle::Persistent {
            return false;
        }
        let lifecycle_by_name: std::collections::BTreeMap<_, _> = {
            let eff = self.deps.config.effective();
            eff.services
                .iter()
                .map(|s| (s.name.clone(), s.lifecycle))
                .collect()
        };
        for (_, handle) in self.deps.registry.all() {
            if handle.name.as_str() == self.init.identity.name.as_str() {
                continue;
            }
            let lifecycle = lifecycle_by_name
                .get(&handle.name)
                .copied()
                .unwrap_or(ananke_config::Lifecycle::OnDemand);
            if lifecycle == ananke_config::Lifecycle::Persistent {
                continue;
            }
            if matches!(
                handle.peek_state(),
                ServiceState::Starting | ServiceState::Running,
            ) {
                return true;
            }
        }
        false
    }

    /// True if a named peer is currently "still busy" for the purpose of
    /// the queued-ensure retry precheck. A peer counts as busy when it
    /// has in-flight work, is making room for its own start, or is in
    /// `Starting` (loading, not yet eligible for eviction) unless this
    /// service outranks it. Without the state-aware branches the 250 ms tick
    /// would re-run the full estimator + packer every tick while a peer
    /// loads, because `inflight == 0` during startup.
    pub(crate) fn peer_still_busy_for_precheck(&self, name: &smol_str::SmolStr) -> bool {
        if self.deps.inflight.current(name) > 0 {
            return true;
        }
        match self.deps.registry.get(name).map(|h| h.peek_state()) {
            Some(ServiceState::Starting) => !self.outranks(name),
            Some(ServiceState::Idle) => self.has_claim(name),
            _ => false,
        }
    }

    /// Whether `name` has pledged memory and waits for its victims to leave
    /// it. Takes the table lock, unlike [`Self::is_making_room`].
    pub(crate) fn has_claim(&self, name: &SmolStr) -> bool {
        self.is_making_room(name) && self.deps.allocations.lock().contains_key(name)
    }

    /// Whether `name` has been told to stop and has not finished.
    pub(crate) fn is_leaving(&self, name: &SmolStr) -> bool {
        self.deps
            .registry
            .get(name)
            .is_some_and(|handle| handle.is_draining())
    }

    /// Whether this service has a strictly higher priority than `peer`.
    fn outranks(&self, peer: &SmolStr) -> bool {
        let effective = self.deps.config.effective();
        let peer_priority = effective
            .services
            .iter()
            .find(|svc| svc.name == *peer)
            .map_or(DEFAULT_SERVICE_PRIORITY, |svc| svc.priority);
        self.current_svc().priority > peer_priority
    }
}
