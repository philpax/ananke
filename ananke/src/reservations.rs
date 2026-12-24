//! Manual reservations: operator-placed holds on device memory.
//!
//! A reservation is stored in the database, so it survives daemon and host
//! restarts until an operator removes it, and mirrored into the shared
//! allocation table under a `reservation:<id>` key. Every placement check
//! sums that row like a service pledge, so ananke never places a service
//! into it, while processes outside ananke may use the memory. No
//! supervisor owns the row, so nothing evicts it. A reservation outranks
//! every service: placing one evicts whatever is in the way, busy and
//! persistent services included; see [`crate::supervise::manual_reservation`].
//!
//! Placing one claims the memory before anything releases it, the way a
//! start that evicts does; see [`crate::supervise::claim`]. The row goes into
//! the table under the same lock the evictions are planned under, the
//! database stores it, and only then do the victims drain. A stored
//! reservation takes over its victims' pledges, so no start can take what a
//! victim releases, while one that fits beside the reservation need not wait
//! for the drains. Until the last victim stops, part of the reserved memory
//! is still in its hands.
//!
//! Once stored, a reservation stands whatever becomes of the drains: a slow
//! one only delays the memory, and a daemon that stops midway loads the
//! reservation again at boot, before it starts any service. Removing it
//! midway returns the pledges to the victims that are still stopping.
//!
//! A dynamic service that is already running can still allocate past the room
//! beside a reservation. Its balloon resolver catches that at the next
//! sample and stops the service; see [`ananke_allocator::balloon`].

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ananke_allocator::AllocationTable;
use ananke_api::{
    events::Event,
    reservations::{
        CreateReservationRequest, CreateReservationResponse, ManualReservation,
        ReservationsResponse, ServiceReservation,
    },
    shared::ServiceStateKind,
};
use ananke_config::DeviceSlot;
use parking_lot::Mutex;
use smol_str::SmolStr;
use tracing::{info, warn};

use crate::{
    api::errors::ApiErrorCode,
    daemon::app_state::AppState,
    supervise::{
        claim::{Eviction, Takeover},
        manual_reservation::{
            CandidateUse, ReservationPlanFailure, manual_reservation_id, manual_reservation_key,
            plan_evictions,
        },
        preview::eviction_candidates,
        state::ServiceState,
    },
};

/// The id a reservation is claimed under until the database assigns one.
/// SQLite counts from 1, so no stored reservation has it.
const UNSTORED_ID: i64 = 0;

/// Longest label accepted, in bytes.
const MAX_LABEL_BYTES: usize = 200;

/// The daemon's manual reservations, keyed by id, plus the lock that
/// serialises placing and removing them.
#[derive(Clone, Default)]
pub struct ReservationStore {
    entries: Arc<Mutex<BTreeMap<i64, Entry>>>,
    changes: Arc<tokio::sync::Mutex<()>>,
}

#[derive(Clone)]
struct Entry {
    reservation: ManualReservation,
    /// What it took over from the services it evicted, in case it is removed
    /// before they have stopped.
    takeover: Takeover,
}

impl ReservationStore {
    /// The stored reservations, oldest first.
    pub fn list(&self) -> Vec<ManualReservation> {
        let entries = self.entries.lock();
        entries.values().map(|e| e.reservation.clone()).collect()
    }
}

/// Load every stored reservation into the store and the allocation table.
/// Called at boot before any service is provisioned, so services start
/// around the reservations rather than the reverse.
pub async fn load(state: &AppState) -> Result<(), ananke_errors::ExpectedError> {
    let rows = state.db.list_manual_reservations().await?;
    let mut entries = state.reservations.entries.lock();
    let mut table = state.allocations.lock();
    for row in rows {
        let mut want = BTreeMap::new();
        let mut devices = BTreeMap::new();
        for (key, mb) in &row.devices {
            let Some(slot) = parse_device(key) else {
                warn!(id = row.reservation_id, device = %key, "skipping reserved device ananke does not know");
                continue;
            };
            want.insert(slot, *mb as u64);
            devices.insert(key.clone(), *mb as u64 * 1024 * 1024);
        }
        table.insert(manual_reservation_key(row.reservation_id), want);
        let reservation = ManualReservation {
            id: row.reservation_id,
            label: row.label,
            created_at_ms: row.created_at_ms,
            devices,
        };
        info!(id = reservation.id, label = ?reservation.label, devices = ?reservation.devices, "manual reservation restored");
        let entry = Entry {
            reservation,
            takeover: Takeover::default(),
        };
        entries.insert(row.reservation_id, entry);
    }
    Ok(())
}

/// The `GET /api/reservations` body; the live `reservations` resource
/// shares it. A service that is stopping is listed until it has, even once an
/// evictor has taken over its whole pledge: it still has the memory.
pub fn reservations_snapshot(state: &AppState) -> ReservationsResponse {
    let table = state.allocations.lock().clone();
    let config = state.config.effective();
    let services = table
        .iter()
        .filter(|(key, _)| manual_reservation_id(key).is_none())
        .filter_map(|(name, row)| {
            let handle = state.registry.get(name)?;
            config.services.iter().find(|s| &s.name == name)?;
            let devices = device_bytes(row);
            let stopping = handle.is_draining();
            (stopping || !devices.is_empty()).then(|| ServiceReservation {
                service: name.to_string(),
                state: if stopping {
                    ServiceStateKind::Draining
                } else {
                    handle.peek_state().kind()
                },
                inflight_count: state.inflight.current(name),
                devices,
            })
        })
        .collect();
    ReservationsResponse {
        manual: state.reservations.list(),
        services,
    }
}

/// Place a manual reservation, evicting whatever services are in the way.
/// Unless the request says otherwise, wait for them to stop.
pub async fn create(
    state: &AppState,
    req: CreateReservationRequest,
) -> Result<CreateReservationResponse, ApiErrorCode> {
    let label = match req.label.map(|l| l.trim().to_string()) {
        Some(l) if l.len() > MAX_LABEL_BYTES => {
            return Err(invalid(format!(
                "label is longer than {MAX_LABEL_BYTES} bytes"
            )));
        }
        Some(l) if l.is_empty() => None,
        other => other,
    };
    let want = requested_mb(state, &req.devices)?;

    let serial = state.reservations.changes.lock().await;
    let (claim, victims) = claim_memory(state, &want)?;

    let created_at_ms = ananke_tracking::now_unix_ms();
    let stored_mb: BTreeMap<String, i64> = want
        .iter()
        .map(|(slot, mb)| (ananke_supervise::slot_to_key(slot), *mb as i64))
        .collect();
    let id = state
        .db
        .insert_manual_reservation(label.as_deref(), created_at_ms, &stored_mb)
        .await
        .map_err(|e| ApiErrorCode::PersistFailed {
            what: "the reservation to the local store",
            reason: e.to_string(),
        })?;
    let (eviction, takeover) = claim.store(id);
    let reservation = ManualReservation {
        id,
        label,
        created_at_ms,
        devices: device_bytes(&want),
    };
    let entry = Entry {
        reservation: reservation.clone(),
        takeover,
    };
    state.reservations.entries.lock().insert(id, entry);
    info!(id, label = ?reservation.label, devices = ?reservation.devices, evicted = ?victims, "manual reservation placed");
    state.events.publish(Event::ReservationPlaced {
        id,
        label: reservation.label.clone(),
        devices: reservation.devices.clone(),
        evicted: victims.clone(),
        at_ms: created_at_ms,
    });
    eviction.publish_pledges(&state.supervisor_deps());

    // In a task of its own, so that every victim is stopped whether or not
    // the request is still there to wait for it.
    let drained = tokio::spawn(eviction.drain());
    // The memory is claimed, so another placement or a removal need not wait
    // for these drains.
    drop(serial);

    if req.wait.unwrap_or(true)
        && let Err(e) = drained.await
    {
        warn!(id, error = %e, "eviction task failed");
    }
    Ok(CreateReservationResponse {
        reservation,
        evicted: victims.iter().map(ToString::to_string).collect(),
    })
}

/// Remove a manual reservation, releasing its memory to placement.
pub async fn remove(state: &AppState, id: i64) -> Result<(), ApiErrorCode> {
    let _serial = state.reservations.changes.lock().await;
    let entry = state.reservations.entries.lock().get(&id).cloned();
    let Some(Entry {
        reservation,
        takeover,
    }) = entry
    else {
        return Err(ApiErrorCode::ReservationNotFound { id });
    };
    state
        .db
        .delete_manual_reservation(id)
        .await
        .map_err(|e| ApiErrorCode::PersistFailed {
            what: "the reservation's removal to the local store",
            reason: e.to_string(),
        })?;
    {
        let mut table = state.allocations.lock();
        table.remove(&manual_reservation_key(id));
        takeover.give_back(&mut table);
    }
    state.reservations.entries.lock().remove(&id);
    takeover.publish_pledges(&state.supervisor_deps());
    info!(id, label = ?reservation.label, "manual reservation removed");
    state.events.publish(Event::ReservationRemoved {
        id,
        label: reservation.label,
        at_ms: ananke_tracking::now_unix_ms(),
    });
    Ok(())
}

/// Plan which services to evict for `want` and claim its memory, under one
/// hold of the table lock, so no start is admitted between the two.
fn claim_memory(
    state: &AppState,
    want: &BTreeMap<DeviceSlot, u64>,
) -> Result<(Claim, Vec<SmolStr>), ApiErrorCode> {
    let snapshot = state.snapshot.read().clone();
    let deps = state.supervisor_deps();
    let now = tokio::time::Instant::now();
    let key = manual_reservation_key(UNSTORED_ID);

    let in_use = |name: &str| {
        let handle = state.registry.get(name);
        let name = SmolStr::new(name);
        // Callers waiting on a start are not in flight until it succeeds. One
        // that is still making room is `Idle`, with a pledge.
        let starting = handle.as_ref().is_some_and(|handle| {
            matches!(
                handle.peek_state(),
                ServiceState::Starting | ServiceState::Idle
            )
        });
        CandidateUse {
            stopping: handle.is_some_and(|handle| handle.is_draining()),
            in_flight: state.inflight.current(&name).max(u64::from(starting)),
            last_used_age_ms: state
                .activity
                .last(&name)
                .map(|t| now.saturating_duration_since(t).as_millis()),
        }
    };

    let mut table = state.allocations.lock();
    let (eviction, victims) = loop {
        let candidates = eviction_candidates(&key, &deps, &table, Duration::ZERO);
        let victims = plan_evictions(want, &snapshot, &table, &candidates, in_use).map_err(
            |ReservationPlanFailure::NoFit { reason }| ApiErrorCode::ReservationNoFit { reason },
        )?;
        // A reload can take a victim out of the registry in between. The next
        // plan does without it.
        if let Some(eviction) = Eviction::announce(&state.registry, &key, &victims) {
            break (eviction, victims);
        }
    };
    table.insert(key, want.clone());
    let claim = Claim {
        allocations: state.allocations.clone(),
        want: want.clone(),
        eviction,
    };
    Ok((claim, victims))
}

/// A reservation's memory, held in the allocation table while the database
/// stores the reservation. Dropping the claim releases the memory, so one
/// that could not be stored leaves nothing behind. For the same reason it
/// takes nothing over from its victims until then: they are still running,
/// and would be left with less than they use.
struct Claim {
    allocations: Arc<Mutex<AllocationTable>>,
    want: BTreeMap<DeviceSlot, u64>,
    eviction: Eviction,
}

impl Claim {
    /// Pledge the memory to the id the database assigned, taking over the
    /// victims' pledges. Returns the services to stop and what they gave up.
    fn store(mut self, id: i64) -> (Eviction, Takeover) {
        let mut eviction = std::mem::take(&mut self.eviction);
        let mut table = self.allocations.lock();
        table.remove(&manual_reservation_key(UNSTORED_ID));
        let key = manual_reservation_key(id);
        eviction.rename(&key);
        let takeover = eviction.take_over_returnably(&mut table, &key, &self.want);
        (eviction, takeover)
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.allocations
            .lock()
            .remove(&manual_reservation_key(UNSTORED_ID));
    }
}

/// Validate the requested devices against the current snapshot and convert
/// bytes to whole MiB: rounded up, but to no more than the device holds. A
/// device's size is rarely a whole number of MiB, and services are pledged
/// whole ones, so none can use what is left over.
fn requested_mb(
    state: &AppState,
    devices: &BTreeMap<String, u64>,
) -> Result<BTreeMap<DeviceSlot, u64>, ApiErrorCode> {
    if devices.is_empty() {
        return Err(invalid("a reservation needs at least one device".into()));
    }
    let snapshot = state.snapshot.read().clone();
    let mut want = BTreeMap::new();
    for (key, bytes) in devices {
        let slot = parse_device(key)
            .ok_or_else(|| invalid(format!("unknown device `{key}`; use `cpu` or `gpu:N`")))?;
        let Some(total) = snapshot.total_bytes(&slot) else {
            return Err(invalid(format!("device `{key}` is not present")));
        };
        if *bytes == 0 {
            return Err(invalid(format!(
                "device `{key}`: the amount must be positive"
            )));
        }
        if *bytes > total {
            return Err(invalid(format!(
                "device `{key}`: {bytes} bytes is more than its {total} total"
            )));
        }
        want.insert(slot, bytes.div_ceil(1024 * 1024).min(total / (1024 * 1024)));
    }
    Ok(want)
}

/// Parse a device id (`"cpu"` or `"gpu:N"`), in the one spelling the daemon
/// writes. Accepting `gpu:00` as well would let two entries of a request name
/// one GPU, and the later amount would replace the earlier.
fn parse_device(key: &str) -> Option<DeviceSlot> {
    if key == "cpu" {
        return Some(DeviceSlot::Cpu);
    }
    let slot = DeviceSlot::Gpu(key.strip_prefix("gpu:")?.parse().ok()?);
    (ananke_supervise::slot_to_key(&slot) == key).then_some(slot)
}

/// The devices `row` pledges memory on, in bytes.
fn device_bytes(row: &BTreeMap<DeviceSlot, u64>) -> BTreeMap<String, u64> {
    row.iter()
        .filter(|(_, mb)| **mb > 0)
        .map(|(slot, mb)| (ananke_supervise::slot_to_key(slot), mb * 1024 * 1024))
        .collect()
}

fn invalid(reason: String) -> ApiErrorCode {
    ApiErrorCode::InvalidRequest { reason }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "test-fakes")]
    use crate::supervise::{SupervisorHandle, registry::SupervisorRegistry};

    fn claimed() -> (Claim, Arc<Mutex<AllocationTable>>) {
        let want = BTreeMap::from([(DeviceSlot::Cpu, 1024)]);
        let allocations = Arc::new(Mutex::new(AllocationTable::from([(
            manual_reservation_key(UNSTORED_ID),
            want.clone(),
        )])));
        let claim = Claim {
            allocations: allocations.clone(),
            want,
            eviction: Eviction::default(),
        };
        (claim, allocations)
    }

    #[test]
    fn a_stored_claim_holds_its_memory_under_the_assigned_id() {
        let (claim, allocations) = claimed();
        claim.store(7);
        assert_eq!(
            *allocations.lock(),
            AllocationTable::from([(
                manual_reservation_key(7),
                BTreeMap::from([(DeviceSlot::Cpu, 1024)]),
            )])
        );
    }

    #[test]
    fn a_claim_that_was_not_stored_releases_its_memory() {
        let (claim, allocations) = claimed();
        drop(claim);
        assert!(allocations.lock().is_empty());
    }

    /// The victims of a claim that fails are never told to stop, so they must
    /// still have all of their pledges.
    #[cfg(feature = "test-fakes")]
    #[test]
    fn victims_keep_their_pledges_until_the_claim_is_stored() {
        for (stored, left) in [(true, 1024), (false, 2048)] {
            let (mut handle, _mailbox) = SupervisorHandle::stub_with_mailbox();
            handle.name = "victim".into();
            handle.set_run_for_test(1);
            let registry = SupervisorRegistry::new();
            registry.insert("victim".into(), Arc::new(handle));
            let (mut claim, allocations) = claimed();
            let pledge = BTreeMap::from([(DeviceSlot::Cpu, 2048)]);
            allocations.lock().insert("victim".into(), pledge);
            let key = manual_reservation_key(UNSTORED_ID);
            claim.eviction = Eviction::announce(&registry, &key, [&"victim".into()]).unwrap();

            if stored {
                claim.store(7);
            } else {
                drop(claim);
            }
            assert_eq!(allocations.lock()["victim"][&DeviceSlot::Cpu], left);
        }
    }

    #[test]
    fn device_ids_parse() {
        assert_eq!(parse_device("cpu"), Some(DeviceSlot::Cpu));
        assert_eq!(parse_device("gpu:1"), Some(DeviceSlot::Gpu(1)));
        assert_eq!(parse_device("gpu:x"), None);
        assert_eq!(parse_device("GPU0"), None);
        assert_eq!(parse_device("gpu:00"), None);
        assert_eq!(parse_device("gpu:+1"), None);
    }
}
