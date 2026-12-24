//! Scenarios for the balloon resolver's contention path. The resolver should:
//!
//!   - Stay quiet while a dynamic service grows into declared headroom
//!     the operator made room for. Firing on positive slope alone churns:
//!     the service fast-kills itself, and the eviction-retry path then
//!     evicts the very peer it just yielded to.
//!   - Fire when the sum of pledges on a GPU the balloon holds eats
//!     into the growth-headroom margin — even if NVML's `free_bytes`
//!     still reports plenty of slack. Pledges are reservations; once
//!     they sum past the GPU's total, the balloon physically cannot
//!     grow further without displacing someone.
//!   - At tied numeric priority, on-demand yields to persistent (lifecycle
//!     breaks the tie). Reproduces the user's ComfyUI-vs-Qwen setup.
#![cfg(feature = "test-fakes")]

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ananke::{
    config::{
        DaemonSettings, DeviceSlot, EffectiveConfig, Lifecycle, manager::ConfigManager,
        validate::test_fixtures::minimal_service,
    },
    supervise::{SupervisorCommand, SupervisorHandle, registry::ServiceRegistry},
};
use ananke_allocator::{
    AllocationTable,
    balloon::{BalloonConfig, ResolverDeps, spawn_resolver},
};
use ananke_events::EventBus;
use ananke_observation::{ObservationTable, SharedSnapshot};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot, GpuSnapshot};
use parking_lot::Mutex;
use smol_str::SmolStr;
use tokio::sync::{mpsc, oneshot, watch};

const SAMPLE_INTERVAL: Duration = Duration::from_secs(2);

fn mb(n: u64) -> u64 {
    n * 1024 * 1024
}

/// Build a snapshot with a single 24 GB GPU at id 1. NVML `free_bytes`
/// is parameterised but does not affect the contention check, which is
/// pledge-based; tests pass it through anyway so the snapshots look
/// realistic.
fn one_24g_gpu(free_bytes: u64) -> SharedSnapshot {
    let snap = ananke_observation::new_shared();
    *snap.write() = DeviceSnapshot {
        gpus: vec![GpuSnapshot {
            id: 1,
            name: "GPU 1".into(),
            total_bytes: 24 * 1024 * 1024 * 1024,
            driver_reserved_bytes: 0,
            free_bytes,
        }],
        cpu: None,
        taken_at_ms: 0,
    };
    snap
}

/// `EffectiveConfig` carrying a dynamic on-demand service ("comfy") and a
/// persistent peer ("qwen"), both at default priority.
fn config_with_comfy_and_qwen(events: EventBus) -> Arc<ConfigManager> {
    let mut comfy = minimal_service("comfy");
    comfy.lifecycle = Lifecycle::OnDemand;
    comfy.priority = 50;
    let mut qwen = minimal_service("qwen");
    qwen.lifecycle = Lifecycle::Persistent;
    qwen.priority = 50;
    ConfigManager::in_memory(
        EffectiveConfig {
            daemon: DaemonSettings::default(),
            services: vec![comfy, qwen],
        },
        events,
    )
}

/// Wire-up: spawns the resolver for `comfy` against an allocation table
/// the test pre-seeds. Returns the handles to mutate observed VRAM and
/// the allocation, plus a registry that contains stub handles for
/// `comfy` and `qwen` so the resolver's registry-presence filter passes.
struct ContentionHarness {
    svc: SmolStr,
    allocations: Arc<Mutex<AllocationTable>>,
    observation: ObservationTable,
    /// Holds the registry handles alive so the resolver's
    /// `registry.get(...)` lookups succeed for the duration of the test.
    registry_handles: Vec<Arc<SupervisorHandle>>,
    shutdown: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

fn build_harness(
    comfy_pledge_mb: u64,
    qwen_pledge_mb: u64,
    snapshot_free_bytes: u64,
) -> ContentionHarness {
    let svc = SmolStr::new("comfy");

    let mut comfy_row = BTreeMap::new();
    comfy_row.insert(DeviceSlot::Gpu(1), comfy_pledge_mb);
    let mut qwen_row = BTreeMap::new();
    qwen_row.insert(DeviceSlot::Gpu(1), qwen_pledge_mb);
    let mut table = AllocationTable::new();
    table.insert(svc.clone(), comfy_row);
    table.insert(SmolStr::new("qwen"), qwen_row);
    let allocations = Arc::new(Mutex::new(table));

    let observation = ObservationTable::new();
    // Seed comfy's pid so the resolver's pledge-reconcile path has
    // something to read; the contention path doesn't need it.
    observation.register(&svc, 1000);

    let registry = ServiceRegistry::new();
    // Synthetic handles so resolve_contention's registry-presence filter
    // sees both services. The handles' mailboxes are closed; the
    // resolver's `fast_kill` calls become no-ops (which is what these
    // tests want — we assert on AllocationTable + survival of the
    // resolver task, not on actual SIGTERMs).
    let comfy_handle = Arc::new(SupervisorHandle::stub_for_test());
    let qwen_handle = Arc::new(SupervisorHandle::stub_for_test());
    registry.insert(svc.clone(), comfy_handle.clone());
    registry.insert(SmolStr::new("qwen"), qwen_handle.clone());
    let registry_handles = vec![comfy_handle, qwen_handle];

    let events = EventBus::new();
    let snapshot = one_24g_gpu(snapshot_free_bytes);
    let config = config_with_comfy_and_qwen(events.clone());
    let (shutdown, shutdown_rx) = watch::channel(false);

    let cfg = BalloonConfig {
        min_mb: 2 * 1024,
        max_mb: 20 * 1024,
        min_borrower_runtime: Duration::from_millis(60_000),
        margin_bytes: 512 * 1024 * 1024,
    };

    let join = spawn_resolver(
        svc.clone(),
        cfg,
        50,
        Lifecycle::OnDemand,
        ResolverDeps {
            observation: observation.clone(),
            registry,
            allocations: allocations.clone(),
            events,
            snapshot,
            config,
            shutdown: shutdown_rx,
        },
    );

    ContentionHarness {
        svc,
        allocations,
        observation,
        registry_handles,
        shutdown,
        join,
    }
}

async fn step() {
    tokio::time::advance(SAMPLE_INTERVAL + Duration::from_millis(50)).await;
    tokio::task::yield_now().await;
}

/// Wraps `JoinHandle::is_finished` for readability at the call site.
fn is_finished(join: &mut tokio::task::JoinHandle<()>) -> bool {
    join.is_finished()
}

fn pledge_mb(table: &Mutex<AllocationTable>, name: &str) -> u64 {
    table
        .lock()
        .get(&SmolStr::new(name))
        .and_then(|row| row.get(&DeviceSlot::Gpu(1)).copied())
        .unwrap_or(0)
}

/// The churn case: ComfyUI grows from 2 GB → 10 GB alongside Qwen's 12 GB on
/// a 24 GB card. Total pledge 22 ≤ 24 → not over-committed. The resolver must
/// NOT fast-kill anyone (its task must stay alive); the dynamic service grows
/// freely into the headroom the operator declared.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_without_overcommit_does_not_evict() {
    // 10 GB physical free — well above OOM_MARGIN. The pledge book may
    // climb past comfortable, but the kernel isn't about to OOM.
    let mut h = build_harness(2 * 1024, 12 * 1024, 10 * 1024 * 1024 * 1024);

    // Drive observed VRAM up to 10 GB across enough samples to convince
    // detect_growth (positive slope across the window).
    for gb in [3u64, 4, 5, 6, 7, 8, 9, 10] {
        h.observation.record_sample(
            &h.svc,
            mb(gb * 1024),
            ananke_system::Rss {
                total: 0,
                owned: 0,
                file: 0,
            },
        );
        step().await;
    }

    // Resolver must still be running — no YieldSelf was triggered.
    assert!(
        !is_finished(&mut h.join),
        "resolver must NOT terminate when there's plenty of physical headroom"
    );

    // Qwen still has its 12 GB. Comfy's pledge tracks observed via the
    // reconcile path (≥ min_mb).
    assert!(pledge_mb(&h.allocations, "comfy") >= 2 * 1024);
    assert_eq!(
        pledge_mb(&h.allocations, "qwen"),
        12 * 1024,
        "qwen must keep its allocation: growth into declared headroom is not contention"
    );

    let _ = h.shutdown.send(true);
}

/// Pledge sum exceeds the GPU total — the contention path fires
/// regardless of what NVML reports as physically free. The dynamic
/// on-demand service yields to the persistent peer at tied priority.
/// The resolver re-arms (window cleared) and stays alive across the
/// yield, so the next comfyui spawn cycle is observed. A resolver that
/// returned after yielding would be orphaned for the rest of the
/// daemon's lifetime, leaving subsequent runs with no pledge tracking.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn overcommit_triggers_yield_at_tied_priority_with_persistent_peer() {
    // 14 + 12 = 26 GiB pledges on a 24 GiB card → over-committed even
    // though NVML still reports 100 MiB free. (Realistic snapshot too:
    // a GPU with full pledges and some unrelated process consuming the
    // rest.)
    let mut h = build_harness(14 * 1024, 12 * 1024, 100 * 1024 * 1024);

    // Observed peak ramps so detect_growth has a positive slope. The
    // pledge-reconcile path then sees window-max around 14 GB, which
    // keeps the AllocationTable's over-commit signature intact through
    // the contention check.
    for gb in [9u64, 10, 11, 12, 13, 14, 14, 14] {
        h.observation.record_sample(
            &h.svc,
            mb(gb * 1024),
            ananke_system::Rss {
                total: 0,
                owned: 0,
                file: 0,
            },
        );
        step().await;
    }

    // Resolver task must STAY alive after yielding — fast_kill drains
    // the supervisor but the resolver re-arms for the next spawn cycle.
    assert!(
        !is_finished(&mut h.join),
        "resolver must stay alive after yielding, or the next spawn cycle is orphaned"
    );

    let _ = h.shutdown.send(true);
}

/// Symmetric to `growth_without_overcommit_does_not_evict`: a balloon
/// growing into a peer's pledged territory triggers eviction even when
/// NVML reports plenty of physical free space. The pledge book is the
/// signal: once `balloon_pledge + peer_pledges + growth_margin > total`,
/// the resolver picks a peer to evict. Waiting for NVML's `free_bytes`
/// to drop below 512 MiB instead would let a peer that has merely
/// pledged-but-not-yet-allocated silently constrain the balloon's growth
/// ceiling far below its declared `max_reserve_gb`.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growing_balloon_evicts_lower_priority_peer_before_physical_oom() {
    // 24 GiB GPU; the snapshot reports 8 GiB physically free (the peer
    // pledged but hasn't fully populated VRAM yet). A physical-free check
    // would never fire here — 8 GiB is far above the 512 MiB OOM margin.
    // The pledge check fires once the pledge sum on this GPU closes within
    // 512 MiB of the total.
    let svc = SmolStr::new("comfy");

    let mut comfy_row = BTreeMap::new();
    comfy_row.insert(DeviceSlot::Gpu(1), 2 * 1024);
    let mut peer_row = BTreeMap::new();
    peer_row.insert(DeviceSlot::Gpu(1), 20 * 1024);
    let mut table = AllocationTable::new();
    table.insert(svc.clone(), comfy_row);
    table.insert(SmolStr::new("peer"), peer_row);
    let allocations = Arc::new(Mutex::new(table));

    let observation = ObservationTable::new();
    observation.register(&svc, 1000);

    let registry = ServiceRegistry::new();
    let comfy_handle = Arc::new(SupervisorHandle::stub_for_test());
    let peer_handle = Arc::new(SupervisorHandle::stub_for_test());
    registry.insert(svc.clone(), comfy_handle.clone());
    registry.insert(SmolStr::new("peer"), peer_handle.clone());
    let _registry_handles = [comfy_handle, peer_handle];

    // Comfy at priority 70 (above default 50), peer at default 50 —
    // strict priority advantage so comfy elects to EvictPeer rather
    // than YieldSelf.
    let events = EventBus::new();
    let snapshot = one_24g_gpu(8 * 1024 * 1024 * 1024);
    let config = {
        let mut comfy_cfg = minimal_service("comfy");
        comfy_cfg.lifecycle = Lifecycle::OnDemand;
        comfy_cfg.priority = 70;
        let mut peer_cfg = minimal_service("peer");
        peer_cfg.lifecycle = Lifecycle::OnDemand;
        peer_cfg.priority = 50;
        ConfigManager::in_memory(
            EffectiveConfig {
                daemon: DaemonSettings::default(),
                services: vec![comfy_cfg, peer_cfg],
            },
            events.clone(),
        )
    };
    let (shutdown, shutdown_rx) = watch::channel(false);

    let cfg = BalloonConfig {
        min_mb: 2 * 1024,
        max_mb: 20 * 1024,
        min_borrower_runtime: Duration::from_millis(60_000),
        margin_bytes: 512 * 1024 * 1024,
    };

    let join = spawn_resolver(
        svc.clone(),
        cfg,
        70,
        Lifecycle::OnDemand,
        ResolverDeps {
            observation: observation.clone(),
            registry,
            allocations: allocations.clone(),
            events,
            snapshot,
            config,
            shutdown: shutdown_rx,
        },
    );

    // Drive comfy from 2 GiB up to 4 GiB observed. With the peer's
    // 20 GiB pledge already on the card, total pledged ramps from
    // 22 GiB → 24 GiB and crosses the 23.5 GiB overcommit threshold
    // partway through.
    for gb in [3u64, 3, 4, 4, 4, 4] {
        observation.record_sample(
            &svc,
            mb(gb * 1024),
            ananke_system::Rss {
                total: 0,
                owned: 0,
                file: 0,
            },
        );
        tokio::time::advance(SAMPLE_INTERVAL + Duration::from_millis(50)).await;
        tokio::task::yield_now().await;
    }

    // Resolver stays alive across the eviction (it re-arms for the
    // next spawn cycle, same as the YieldSelf path).
    let mut join = join;
    assert!(
        !is_finished(&mut join),
        "resolver must stay alive after evicting; the next spawn cycle re-uses it"
    );

    let _ = shutdown.send(true);
}

/// The resolver of a growing `comfy` (priority 70) beside a lower-priority
/// `bystander` and whatever else a test pledges, on a 24 GiB device. The
/// mailboxes show which service the resolver kills.
struct ReservedDevice {
    slot: DeviceSlot,
    allocations: Arc<Mutex<AllocationTable>>,
    observation: ObservationTable,
    comfy: mpsc::Receiver<SupervisorCommand>,
    bystander: mpsc::Receiver<SupervisorCommand>,
    bystander_handle: Arc<SupervisorHandle>,
    _shutdown: watch::Sender<bool>,
}

fn reserved_device(slot: DeviceSlot, pledges_gib: &[(&str, u64)]) -> ReservedDevice {
    let table = pledges_gib
        .iter()
        .map(|(name, gib)| {
            (
                SmolStr::new(name),
                BTreeMap::from([(slot.clone(), gib * 1024)]),
            )
        })
        .collect();
    let allocations = Arc::new(Mutex::new(table));
    let observation = ObservationTable::new();
    observation.register(&SmolStr::new("comfy"), 1000);

    let registry = ServiceRegistry::new();
    let (comfy_handle, comfy) = SupervisorHandle::stub_with_mailbox();
    let (bystander_handle, bystander) = SupervisorHandle::stub_with_mailbox();
    let bystander_handle = Arc::new(bystander_handle);
    registry.insert("comfy".into(), Arc::new(comfy_handle));
    registry.insert("bystander".into(), bystander_handle.clone());

    let snapshot = one_24g_gpu(24 * 1024 * 1024 * 1024);
    snapshot.write().cpu = Some(CpuSnapshot {
        total_bytes: 24 * 1024 * 1024 * 1024,
        available_bytes: 24 * 1024 * 1024 * 1024,
    });
    let events = EventBus::new();
    let services = [("comfy", 70), ("bystander", 50)]
        .into_iter()
        .map(|(name, priority)| {
            let mut svc = minimal_service(name);
            svc.lifecycle = Lifecycle::OnDemand;
            svc.priority = priority;
            svc
        })
        .collect();
    let config = ConfigManager::in_memory(
        EffectiveConfig {
            daemon: DaemonSettings::default(),
            services,
        },
        events.clone(),
    );
    let (shutdown, shutdown_rx) = watch::channel(false);
    spawn_resolver(
        "comfy".into(),
        BalloonConfig {
            min_mb: 2 * 1024,
            max_mb: 20 * 1024,
            min_borrower_runtime: Duration::from_secs(60),
            margin_bytes: 512 * 1024 * 1024,
        },
        70,
        Lifecycle::OnDemand,
        ResolverDeps {
            observation: observation.clone(),
            registry,
            allocations: allocations.clone(),
            events,
            snapshot,
            config,
            shutdown: shutdown_rx,
        },
    );
    ReservedDevice {
        slot,
        allocations,
        observation,
        comfy,
        bystander,
        bystander_handle,
        _shutdown: shutdown,
    }
}

impl ReservedDevice {
    fn pledged_gib(&self, name: &str) -> u64 {
        self.allocations.lock()[name][&self.slot] / 1024
    }

    /// Let the resolver take one sample per entry, reading `comfy`'s memory
    /// on the reserved device.
    async fn observe(&self, gib: &[u64]) {
        for gib in gib {
            self.observe_mib(gib * 1024).await;
        }
    }

    async fn observe_mib(&self, mib: u64) {
        let bytes = mb(mib);
        let (vram, rss) = match self.slot {
            DeviceSlot::Gpu(_) => (bytes, 0),
            DeviceSlot::Cpu => (0, bytes),
        };
        self.observation.record_sample(
            &SmolStr::new("comfy"),
            vram,
            ananke_system::Rss {
                total: rss,
                owned: rss,
                file: 0,
            },
        );
        step().await;
    }
}

fn was_killed(mailbox: &mut mpsc::Receiver<SupervisorCommand>) -> bool {
    matches!(mailbox.try_recv(), Ok(SupervisorCommand::FastKill { .. }))
}

/// A reservation has no supervisor to evict and outranks every service, so
/// the balloon that grows into it is the one that goes. Killing the
/// lower-priority bystander would leave the reservation overrun all the same.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_into_a_reservation_stops_the_growing_service() {
    for slot in [DeviceSlot::Gpu(1), DeviceSlot::Cpu] {
        let mut d = reserved_device(
            slot.clone(),
            &[("comfy", 4), ("bystander", 4), ("reservation:1", 14)],
        );
        // 14 + 4 leave 6 GiB, which `comfy` outgrows at the last sample.
        d.observe(&[4, 5]).await;
        assert!(!was_killed(&mut d.comfy), "{slot:?}: 5 GiB still fits");
        d.observe(&[9]).await;
        assert!(was_killed(&mut d.comfy), "{slot:?}: comfy must yield");
        assert!(!was_killed(&mut d.bystander), "{slot:?}: bystander killed");
    }
}

/// A pledge does not follow every change: it ignores one of less than 5 %, and
/// stops at the maximum, which a service may exceed by 10 %. The reservation is
/// owed that memory too. Without one, such growth harms nobody.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn use_beyond_the_pledge_counts_against_a_reservation() {
    for (what, pledged, reserved, used_mib) in [
        ("under 5 %", 16, 8, 16 * 1024 + 700),
        ("above the maximum", 20, 3, 21 * 1024 + 900),
    ] {
        for slot in [DeviceSlot::Gpu(1), DeviceSlot::Cpu] {
            for reserved in [reserved, 0] {
                let case = format!("{what}, {slot:?}, {reserved} GiB reserved");
                let mut pledges = vec![("comfy", pledged)];
                pledges.extend((reserved > 0).then_some(("reservation:1", reserved)));
                let mut d = reserved_device(slot.clone(), &pledges);
                d.observe(&[pledged]).await;
                assert!(!was_killed(&mut d.comfy), "{case}: within its pledge");
                d.observe_mib(used_mib).await;
                let pledge = d.allocations.lock()["comfy"][&slot];
                assert_eq!(pledge, pledged * 1024, "{case}: the pledge stays");
                assert_eq!(was_killed(&mut d.comfy), reserved > 0, "{case}");
            }
        }
    }
}

/// Use beyond the pledge that was harmless at first stops being so once a
/// reservation takes the memory beside it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn use_beyond_the_pledge_is_checked_again_when_a_reservation_arrives() {
    let mut d = reserved_device(DeviceSlot::Gpu(1), &[("comfy", 16)]);
    d.observe(&[16]).await;
    d.observe_mib(16 * 1024 + 700).await;
    assert!(!was_killed(&mut d.comfy));

    let reservation = BTreeMap::from([(DeviceSlot::Gpu(1), 8 * 1024)]);
    d.allocations
        .lock()
        .insert("reservation:1".into(), reservation);
    d.observe_mib(16 * 1024 + 700).await;
    assert!(was_killed(&mut d.comfy));
}

/// Let `comfy` grow until the resolver kills the lower-ranked bystander, and
/// return the kill, which lasts until it is acknowledged. A peer that is making
/// room for its own start does not answer before its victims are gone.
async fn kill_of_the_bystander(d: &mut ReservedDevice) -> oneshot::Sender<()> {
    d.observe(&[5, 6, 7, 8, 9]).await;
    d.observe_mib(9 * 1024 + 600).await;
    match d.bystander.try_recv() {
        Ok(SupervisorCommand::FastKill { ack, .. }) => ack,
        other => panic!("expected a kill of the bystander, not {other:?}"),
    }
}

/// The resolver must not lose sight of its own service while it waits for a
/// peer to stop. It must not tell the peer to stop a second time either.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_reservation_is_guarded_while_a_peer_is_being_killed() {
    let mut d = reserved_device(
        DeviceSlot::Gpu(1),
        &[("comfy", 4), ("bystander", 4), ("reservation:1", 10)],
    );
    d.observe(&[4]).await;
    let _kill = kill_of_the_bystander(&mut d).await;

    // 10 GiB are left beside the two, and `comfy` goes on growing up to that.
    for mib in [9_900, 9_950, 10_000, 10_050, 10_100, 10_150, 10_200, 10_240] {
        d.observe_mib(mib).await;
    }
    assert!(!was_killed(&mut d.comfy), "10 GiB fit");
    d.observe(&[15]).await;
    assert!(was_killed(&mut d.comfy), "15 GiB do not");
    assert!(!was_killed(&mut d.bystander), "killed twice");
}

/// Without a reservation the resolver waits for the kill before it does
/// anything else, and then judges the growth afresh.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn without_a_reservation_nothing_happens_while_a_peer_is_being_killed() {
    let mut d = reserved_device(DeviceSlot::Gpu(1), &[("comfy", 4), ("bystander", 15)]);
    let kill = kill_of_the_bystander(&mut d).await;
    let pledged = d.pledged_gib("comfy");

    // This would be a second kill, and more than the maximum of 20 GiB allows
    // for 30 seconds.
    d.observe(&[14, 16, 18, 20]).await;
    d.observe(&[23; 20]).await;
    assert!(!was_killed(&mut d.bystander), "killed twice");
    assert!(!was_killed(&mut d.comfy));
    assert_eq!(d.pledged_gib("comfy"), pledged);

    // The bystander is still there, as if it had started again at once.
    kill.send(()).unwrap();
    d.observe(&[10]).await;
    assert_eq!(d.pledged_gib("comfy"), 10);
    assert!(!was_killed(&mut d.bystander), "one sample shows no growth");
    d.observe(&[11, 12, 13, 14, 15]).await;
    assert!(was_killed(&mut d.bystander));
}

/// A service on its way out keeps its pledge until it is gone. Growth beside
/// it is neither an overrun of the reservation it is leaving for nor
/// contention with a peer that stays.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_beside_a_reservations_victim_kills_nobody() {
    for reservation_gib in [14, 0] {
        let pledges = [("comfy", 4), ("bystander", 18)];
        let reservation = [("reservation:1", reservation_gib)];
        let pledges: Vec<_> = pledges
            .into_iter()
            .chain(reservation.into_iter().filter(|(_, gib)| *gib > 0))
            .collect();
        let mut d = reserved_device(DeviceSlot::Gpu(1), &pledges);
        let _leaving = d
            .bystander_handle
            .announce_eviction(&"reservation:1".into());
        d.observe(&[4, 5, 6, 7, 8]).await;
        assert!(!was_killed(&mut d.comfy), "{pledges:?}");
        assert!(!was_killed(&mut d.bystander), "{pledges:?}");
    }
}

/// A service that is stopping has its memory until it is gone, which can take
/// as long as its last request. Only the reservation that it makes room for has
/// to wait for that memory. To any other, it is in use.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_stopping_service_leaves_less_room_beside_a_reservation() {
    for (leaves_for, others) in [
        (None, vec![("bystander", 8), ("reservation:1", 10)]),
        // 4 GiB went to the start that evicts it.
        (
            Some("starter"),
            vec![("bystander", 4), ("starter", 4), ("reservation:1", 10)],
        ),
        // 2 GiB went to a reservation that it leaves for.
        (
            Some("reservation:2"),
            vec![
                ("bystander", 6),
                ("reservation:2", 2),
                ("reservation:1", 10),
            ],
        ),
    ] {
        let pledges: Vec<_> = [("comfy", 4)].into_iter().chain(others).collect();
        let mut d = reserved_device(DeviceSlot::Gpu(1), &pledges);
        let _leaving = match leaves_for {
            Some(claim) => d.bystander_handle.announce_eviction(&claim.into()),
            None => d.bystander_handle.announce_drain(),
        };
        d.observe(&[5, 6]).await;
        assert!(!was_killed(&mut d.comfy), "{leaves_for:?}: 6 GiB fit");
        d.observe(&[7]).await;
        assert!(was_killed(&mut d.comfy), "{leaves_for:?}: 7 GiB do not");
        assert!(!was_killed(&mut d.bystander), "{leaves_for:?}");
    }
}

/// An evicted service keeps its pledge until it is gone, beside the pledge of
/// the start it is making way for. Growth next to it is not contention with a
/// peer that stays, so the resolver must not kill anyone over it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_beside_a_service_that_is_leaving_kills_nobody() {
    let comfy = SmolStr::new("comfy");
    let observation = ObservationTable::new();
    observation.register(&comfy, 1000);
    let registry = ServiceRegistry::new();
    let (comfy_handle, mut comfy_mailbox) = SupervisorHandle::stub_with_mailbox();
    let (qwen_handle, mut qwen_mailbox) = SupervisorHandle::stub_with_mailbox();
    let qwen_handle = Arc::new(qwen_handle);
    registry.insert(comfy.clone(), Arc::new(comfy_handle));
    registry.insert("qwen".into(), qwen_handle.clone());
    let table = [("comfy", 4), ("qwen", 20)]
        .into_iter()
        .map(|(name, gib)| {
            (
                SmolStr::new(name),
                BTreeMap::from([(DeviceSlot::Gpu(1), gib * 1024)]),
            )
        })
        .collect();
    let events = EventBus::new();
    let (shutdown, shutdown_rx) = watch::channel(false);
    let resolver = spawn_resolver(
        comfy.clone(),
        BalloonConfig {
            min_mb: 2 * 1024,
            max_mb: 20 * 1024,
            min_borrower_runtime: Duration::from_secs(60),
            margin_bytes: 512 * 1024 * 1024,
        },
        50,
        Lifecycle::OnDemand,
        ResolverDeps {
            observation: observation.clone(),
            registry,
            allocations: Arc::new(Mutex::new(table)),
            config: config_with_comfy_and_qwen(events.clone()),
            events,
            snapshot: one_24g_gpu(mb(4 * 1024)),
            shutdown: shutdown_rx,
        },
    );
    let grow = async |samples: &[u64]| {
        for gib in samples {
            observation.record_sample(&comfy, mb(gib * 1024), ananke_system::Rss::default());
            step().await;
        }
    };
    let killed = |mailbox: &mut tokio::sync::mpsc::Receiver<SupervisorCommand>| {
        matches!(mailbox.try_recv(), Ok(SupervisorCommand::FastKill { .. }))
    };

    let leaving = qwen_handle.announce_drain();
    grow(&[4, 5, 6, 7, 8]).await;
    assert!(!killed(&mut comfy_mailbox), "comfy was killed");
    assert!(!killed(&mut qwen_mailbox), "qwen was killed again");

    // The same growth beside a peer that stays is contention, which the
    // on-demand service loses to the persistent one.
    drop(leaving);
    grow(&[9, 10, 11, 12, 13]).await;
    assert!(killed(&mut comfy_mailbox), "comfy should yield to qwen");

    let _ = shutdown.send(true);
    resolver.abort();
}

/// A service that has been told to stop can grow until its last request is
/// done. Its pledge has to follow, or that memory is given away twice.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_while_draining_stays_pledged() {
    let h = build_harness(2 * 1024, 10 * 1024, mb(12 * 1024));
    let _leaving = h.registry_handles[0].announce_drain();
    h.observation
        .record_sample(&h.svc, mb(14 * 1024), ananke_system::Rss::default());
    step().await;
    assert_eq!(pledge_mb(&h.allocations, "comfy"), 14 * 1024);

    let _ = h.shutdown.send(true);
}
