//! Integration test: a start that evicts owns the memory it evicts for from
//! the moment it decides to, so nothing else can start in what a victim
//! releases.
//!
//! A victim is the likeliest taker. It releases its memory, acks the drain,
//! and may find its own next start already waiting in its mailbox, all before
//! the evictor runs again. Every test here ends with the check that matters:
//! the live children never held more than the card has.
#![cfg(feature = "test-fakes")]

mod common;

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use ananke::{
    config::{AllocationMode, DeviceSlot, ServiceConfig, TemplateConfig},
    supervise::{
        EnsureOutcome, SupervisorHandle, await_ensure, drain::DrainReason, state::ServiceState,
    },
};
use ananke_api::events::Event;
use ananke_proxy::InflightGuard;
use common::{
    TestHarness, build_harness,
    gpu::{
        GIB, GPU_TOTAL, gpu_service, live_vram, sample_now, snapshot_with_used,
        spawn_on_demand_sampler,
    },
    minimal_llama_service, reload, wait_until,
};
use smol_str::SmolStr;
use tokio::task::JoinHandle;

/// A harness on the fake GPU, with the most VRAM its children ever held.
struct Card {
    h: TestHarness,
    peak: Arc<AtomicU64>,
    tasks: Vec<JoinHandle<()>>,
}

impl Card {
    async fn new(services: Vec<ServiceConfig>) -> Self {
        let h = build_harness(services).await;
        let peak = Arc::new(AtomicU64::new(0));
        let monitor = tokio::spawn({
            let (peak, spawner) = (peak.clone(), h.process_spawner.clone());
            async move {
                loop {
                    peak.fetch_max(live_vram(&spawner), Ordering::Relaxed);
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        });
        let tasks = vec![spawn_on_demand_sampler(&h), monitor];
        Self { h, peak, tasks }
    }

    fn handle(&self, name: &str) -> Arc<SupervisorHandle> {
        self.h.state.registry.get(name).unwrap()
    }

    fn state_of(&self, name: &str) -> ServiceState {
        self.handle(name).peek_state()
    }

    fn holds(&self, name: &str) -> bool {
        self.h.state.allocations.lock().contains_key(name)
    }

    /// Request `name`, and return once the request is in its mailbox. The
    /// task resolves to whether it was served.
    async fn request(&self, name: &str) -> JoinHandle<Result<(), String>> {
        let handle = self.handle(name);
        let request = tokio::spawn(async move {
            match await_ensure(&handle, Duration::from_secs(120)).await {
                EnsureOutcome::Ready { .. } => Ok(()),
                EnsureOutcome::Failed(f) => Err(format!("{f:?}")),
            }
        });
        tokio::time::sleep(Duration::from_millis(1)).await;
        request
    }

    async fn start(&self, name: &str) {
        self.request(name).await.await.unwrap().unwrap();
        sample_now(&self.h).await;
    }

    /// Add a dynamic service the way a config reload does, which gives it the
    /// balloon resolver that tracks its pledge.
    async fn add_dynamic(&self, name: &str, min_gib: u64, max_gib: u64, priority: u8) {
        let mut svc = service(name, min_gib, priority);
        svc.private_port = self.h.new_echo_port();
        svc.allocation_mode = AllocationMode::Dynamic {
            min_mb: min_gib * 1024,
            max_mb: max_gib * 1024,
            min_borrower_runtime_ms: 60_000,
        };
        let mut services = self.h.state.config.effective().services.clone();
        services.push(svc);
        reload(&self.h, services, &[name]);
        wait_until("the service to be added", || {
            self.h.state.registry.get(name).is_some()
        })
        .await;
    }

    /// Let the resolver see that `name` uses `gib` GiB.
    async fn observe(&self, name: &str, gib: u64) {
        self.h
            .state
            .observation
            .record_sample(&name.into(), gib * GIB, Default::default());
        tokio::time::sleep(Duration::from_secs(5)).await;
    }

    fn pledged_gib(&self, name: &str) -> u64 {
        self.h.state.allocations.lock()[name][&DeviceSlot::Gpu(0)] / 1024
    }

    /// Keep a request in flight on `name`, which holds its drain open.
    fn keep_busy(&self, name: &str) -> InflightGuard {
        InflightGuard::new(self.h.state.inflight.counter(&SmolStr::new(name)))
    }

    /// Check that `running` and nothing else is up and pledged, and that the
    /// card was never shared by more than fits on it.
    async fn finish(self, running: &[&str]) {
        for name in running {
            assert_eq!(self.state_of(name), ServiceState::Running, "{name}");
        }
        let pledged: BTreeSet<SmolStr> = self.h.state.allocations.lock().keys().cloned().collect();
        assert_eq!(pledged, running.iter().map(SmolStr::new).collect());
        tokio::time::sleep(Duration::from_millis(50)).await;
        let peak = self.peak.load(Ordering::Relaxed);
        assert!(
            peak <= GPU_TOTAL,
            "{} GiB in use on a {} GiB card",
            peak / GIB,
            GPU_TOTAL / GIB
        );
        for task in self.tasks {
            task.abort();
        }
        self.h.cleanup().await;
    }
}

/// A service whose drain lasts as long as a request is in flight.
fn service(name: &str, gib: u64, priority: u8) -> ServiceConfig {
    let mut svc = gpu_service(name, gib);
    svc.priority = priority;
    svc.max_request_duration_ms = 600_000;
    svc.drain_timeout_ms = 0;
    svc
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_running_victim_cannot_take_its_memory_back() {
    let card = Card::new(vec![service("small", 14, 40), service("big", 14, 60)]).await;
    card.start("small").await;
    let busy = card.keep_busy("small");

    let big = card.request("big").await;
    assert_eq!(card.state_of("small"), ServiceState::Draining);
    let small_again = card.request("small").await;
    drop(busy);

    big.await.unwrap().unwrap();
    let refused = small_again.await.unwrap().unwrap_err();
    assert!(refused.contains("InsufficientCapacity"), "{refused}");
    card.finish(&["big"]).await;
}

/// A fixed placement skips the packer and picks its victims separately.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_victim_of_a_fixed_placement_cannot_take_its_memory_back() {
    let [small, big] = [("small", 40), ("big", 60)].map(|(name, priority)| {
        let mut svc = service(name, 0, priority);
        svc.template_config = minimal_llama_service(name, 0).template_config;
        svc.allocation_mode = AllocationMode::None;
        // Two do not fit in the host's 64 GiB.
        svc.placement_override = BTreeMap::from([(DeviceSlot::Cpu, 40 * 1024)]);
        svc
    });
    let card = Card::new(vec![small, big]).await;
    card.start("small").await;
    let busy = card.keep_busy("small");

    let big = card.request("big").await;
    assert_eq!(card.state_of("small"), ServiceState::Draining);
    let small_again = card.request("small").await;
    drop(busy);

    big.await.unwrap().unwrap();
    let refused = small_again.await.unwrap().unwrap_err();
    assert!(refused.contains("InsufficientCapacity"), "{refused}");
    card.finish(&["big"]).await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_starting_victim_cannot_take_its_memory_back() {
    let card = Card::new(vec![service("small", 14, 40), service("big", 14, 60)]).await;
    // Never healthy, and slow to die once the eviction aborts its start.
    card.h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    card.h.process_spawner.set_ignore_sigterm(true);
    let small = card.request("small").await;
    wait_until("small to spawn", || {
        card.handle("small").peek().pid.is_some()
    })
    .await;
    card.h.process_spawner.set_ignore_sigterm(false);
    sample_now(&card.h).await;

    let big = card.request("big").await;
    let small_again = card.request("small").await;
    assert_eq!(card.state_of("small"), ServiceState::Starting);
    card.h.echo_state.unhealthy.store(false, Ordering::Relaxed);

    let aborted = small.await.unwrap().unwrap_err();
    assert!(aborted.contains("aborted by drain"), "{aborted}");
    big.await.unwrap().unwrap();
    let refused = small_again.await.unwrap().unwrap_err();
    assert!(refused.contains("InsufficientCapacity"), "{refused}");
    card.finish(&["big"]).await;
}

/// Not every pledge is checked against the claim: a dynamic service's grows
/// with its use. A start that finds its memory gone after the drains must not
/// run, and must not keep its claim either.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_eviction_that_fails_halfway_gives_its_claim_up() {
    let card = Card::new(vec![
        service("first", 10, 40),
        service("second", 10, 40),
        service("big", 20, 60),
    ])
    .await;
    card.start("first").await;
    card.start("second").await;
    let busy = card.keep_busy("second");

    let big = card.request("big").await;
    wait_until("one victim to be gone and the other to drain", || {
        !card.holds("first") && card.state_of("second") == ServiceState::Draining
    })
    .await;
    assert!(card.holds("big"), "the claim should precede the drains");
    card.h.state.allocations.lock().insert(
        "grown".into(),
        BTreeMap::from([(DeviceSlot::Gpu(0), 10 * 1024)]),
    );
    drop(busy);

    big.await.unwrap().unwrap_err();
    assert!(!card.holds("big"), "the failed start kept its claim");
    assert_eq!(card.state_of("big"), ServiceState::Idle);
    assert_eq!(live_vram(&card.h.process_spawner), 0);

    card.h.state.allocations.lock().remove("grown");
    card.start("big").await;
    card.finish(&["big"]).await;
}

/// Both starts plan to replace the same victim, and only one can have its
/// memory. The other waits its turn.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn two_starts_that_evict_the_same_service_do_not_both_run() {
    let card = Card::new(vec![
        service("victim", 14, 40),
        service("one", 14, 60),
        service("two", 14, 60),
    ])
    .await;
    card.start("victim").await;
    let busy = card.keep_busy("victim");

    let one = card.request("one").await;
    let two = card.request("two").await;
    assert_eq!(card.state_of("victim"), ServiceState::Draining);
    drop(busy);

    one.await.unwrap().unwrap();
    two.await.unwrap().unwrap();
    assert_eq!(card.state_of("one"), ServiceState::Idle);
    card.finish(&["two"]).await;
}

/// An idle service can be evicted by one it outranks. If its own next request
/// is ahead of the drain in its mailbox, it must not evict the evictor in
/// turn: each would wait for the other to drain, forever. It waits until the
/// evictor has a child to stop, and then takes the card by rank.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_victim_that_outranks_its_evictor_does_not_deadlock_with_it() {
    let mut high = service("high", 14, 60);
    high.idle_timeout_ms = Some(5_000);
    let card = Card::new(vec![high, service("low", 14, 40)]).await;
    card.h.process_spawner.set_ignore_sigterm(true);
    card.start("high").await;
    card.h.process_spawner.set_ignore_sigterm(false);

    // The idle timeout is killing `high`, which takes its whole stop grace
    // and leaves its mailbox unread.
    tokio::time::sleep(Duration::from_secs(6)).await;
    card.h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    let high_again = card.request("high").await;
    let low = card.request("low").await;

    let aborted = tokio::time::timeout(Duration::from_secs(60), low)
        .await
        .expect("the two services are waiting for each other")
        .unwrap()
        .unwrap_err();
    assert!(aborted.contains("aborted by drain"), "{aborted}");
    card.h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    high_again.await.unwrap().unwrap();
    assert_eq!(card.state_of("low"), ServiceState::Idle);
    card.finish(&["high"]).await;
}

/// An eviction needs room for whichever is larger, the start or its victims,
/// and never for both at once. A service that fits beside either is served
/// while the eviction is still under way, whatever its priority.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_fits_throughout_an_eviction_does_not_wait_for_it() {
    for priority in [30, 40, 50, 60, 70] {
        let card = Card::new(vec![
            service("victim", 10, 40),
            service("evictor", 16, 60),
            service("small", 8, priority),
        ])
        .await;
        card.start("victim").await;
        let busy = card.keep_busy("victim");
        let evictor = card.request("evictor").await;
        assert_eq!(card.state_of("victim"), ServiceState::Draining);

        let small = card.request("small").await;
        let served = tokio::time::timeout(Duration::from_secs(1), small)
            .await
            .unwrap_or_else(|_| panic!("priority {priority} waits for the drain"));
        assert_eq!(served.unwrap(), Ok(()), "priority {priority}");
        assert_eq!(card.state_of("victim"), ServiceState::Draining);

        drop(busy);
        evictor.await.unwrap().unwrap();
        card.finish(&["evictor", "small"]).await;
    }
}

/// A victim's pledge passes to its evictor at the claim, and what it holds
/// beyond that stays until it is gone. Both changes are announced.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_victim_hands_its_pledge_to_its_evictor() {
    let card = Card::new(vec![service("victim", 20, 40), service("evictor", 14, 60)]).await;
    card.start("victim").await;
    let busy = card.keep_busy("victim");
    let mut events = card.h.state.events.subscribe();
    let evictor = card.request("evictor").await;

    assert_eq!(card.pledged_gib("victim"), 6);
    assert_eq!(card.pledged_gib("evictor"), 14);
    let mut announced = BTreeMap::new();
    while let Ok(event) = events.try_recv() {
        if let Event::AllocationChanged {
            service,
            reservations,
            ..
        } = event
        {
            announced.insert(service.to_string(), reservations["gpu:0"] / GIB);
        }
    }
    let expected = [("victim", 6), ("evictor", 14)].map(|(name, gib)| (name.to_string(), gib));
    assert_eq!(announced, BTreeMap::from(expected));

    drop(busy);
    evictor.await.unwrap().unwrap();
    card.finish(&["evictor"]).await;
}

/// Evictions that overlap do not finish together. `late` fits beside both
/// victims, and beside both evictors, but not beside the first evictor and the
/// second victim, which is what is on the card in between.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_fits_only_before_and_after_two_evictions_waits() {
    for (priority, outranks) in [(30, false), (70, true)] {
        let card = Card::new(vec![
            service("victim-1", 4, 40),
            service("victim-2", 10, 40),
            service("evictor-1", 14, 60),
            service("evictor-2", 2, 60),
            service("late", 8, priority),
        ])
        .await;
        card.start("victim-1").await;
        card.start("victim-2").await;
        let busy_1 = card.keep_busy("victim-1");
        let busy_2 = card.keep_busy("victim-2");
        let evictor_1 = card.request("evictor-1").await;
        assert_eq!(card.state_of("victim-2"), ServiceState::Running);
        let evictor_2 = card.request("evictor-2").await;
        assert_eq!(card.state_of("victim-2"), ServiceState::Draining);

        let late = card.request("late").await;
        drop(busy_1);
        evictor_1.await.unwrap().unwrap();
        assert_ne!(card.state_of("late"), ServiceState::Running);
        drop(busy_2);
        evictor_2.await.unwrap().unwrap();
        if outranks {
            late.await.unwrap().unwrap();
        } else {
            let refused = late.await.unwrap().unwrap_err();
            assert!(refused.contains("InsufficientCapacity"), "{refused}");
            card.start("late").await;
        }
        card.finish(&["evictor-1", "evictor-2", "late"]).await;
    }
}

/// The same with one eviction, beside a service that is stopping for another
/// reason: its memory is not the evictor's to count on.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_unrelated_drain_does_not_make_room_during_an_eviction() {
    let card = Card::new(vec![
        service("victim", 4, 40),
        service("stopping", 10, 40),
        service("evictor", 14, 60),
        service("late", 10, 30),
    ])
    .await;
    card.start("victim").await;
    card.start("stopping").await;
    let busy_victim = card.keep_busy("victim");
    let busy_stopping = card.keep_busy("stopping");
    let evictor = card.request("evictor").await;
    let stopping = card.handle("stopping");
    let stop = tokio::spawn(async move { stopping.begin_drain(DrainReason::UserKilled).await });
    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!(card.state_of("stopping"), ServiceState::Draining);

    let refused = card.request("late").await.await.unwrap().unwrap_err();
    assert!(refused.contains("InsufficientCapacity"), "{refused}");
    drop(busy_victim);
    evictor.await.unwrap().unwrap();
    drop(busy_stopping);
    stop.await.unwrap();
    card.start("late").await;
    card.finish(&["evictor", "late"]).await;
}

/// A drain can outlast the queue's grace many times over, and the start that
/// asked for it is not what the grace is there to give up on.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn waiting_for_a_start_that_is_making_room_costs_no_grace() {
    let card = Card::new(vec![
        service("victim", 10, 40),
        service("evictor", 16, 60),
        service("next", 12, 60),
    ])
    .await;
    card.start("victim").await;
    let busy = card.keep_busy("victim");
    let evictor = card.request("evictor").await;
    let next = card.request("next").await;

    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(!next.is_finished(), "gave up during the drain");
    drop(busy);
    evictor.await.unwrap().unwrap();
    next.await.unwrap().unwrap();
    card.finish(&["next"]).await;
}

/// The same for a queued start's own eviction. If that fails, the next look
/// at the card says why; there is no busy peer to blame.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_queued_start_whose_own_eviction_fails_is_told_why() {
    let mut peer = service("peer", 14, 60);
    peer.stop_grace_ms = 30_000;
    let card = Card::new(vec![peer, service("queued", 14, 60)]).await;
    card.h.process_spawner.set_ignore_sigterm(true);
    card.start("peer").await;
    card.h.process_spawner.set_ignore_sigterm(false);
    let busy = card.keep_busy("peer");
    let queued = card.request("queued").await;
    drop(busy);
    wait_until("the queued start to evict its peer", || {
        card.state_of("peer") == ServiceState::Draining
    })
    .await;
    card.h.state.allocations.lock().insert(
        "grown".into(),
        BTreeMap::from([(DeviceSlot::Gpu(0), 14 * 1024)]),
    );

    let refused = queued.await.unwrap().unwrap_err();
    assert!(!refused.contains("Blocked"), "{refused}");
    assert!(refused.contains("weights do not fit"), "{refused}");
    card.h.state.allocations.lock().remove("grown");
    card.start("queued").await;
    card.finish(&["queued"]).await;
}

/// A dynamic service can grow while it finishes its last requests, whoever
/// told it to stop. Two starts that each fit beside its old pledge do not fit
/// beside what it uses, and free memory shows neither of them yet.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_grows_while_it_stops_is_counted_in_full() {
    let card = Card::new(vec![service("a", 8, 50), service("b", 8, 50)]).await;
    card.add_dynamic("comfy", 2, 20, 40).await;
    card.start("comfy").await;
    card.observe("comfy", 2).await;
    let busy = card.keep_busy("comfy");
    let comfy = card.handle("comfy");
    let stop = tokio::spawn(async move { comfy.begin_drain(DrainReason::UserKilled).await });

    card.observe("comfy", 14).await;
    assert_eq!(card.pledged_gib("comfy"), 14);
    *card.h.state.snapshot.write() = snapshot_with_used(14 * GIB);
    card.request("a").await.await.unwrap().unwrap();
    let b = card.request("b").await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_ne!(card.state_of("b"), ServiceState::Running);

    drop(busy);
    stop.await.unwrap();
    // `b` was refused, or is still waiting for the room.
    if b.await.unwrap().is_err() {
        card.start("b").await;
    }
    card.finish(&["a", "b"]).await;
}

/// A dynamic service goes on using its memory while it is evicted, and may
/// grow. The evictor's claim covers it up to the size of the claim, so a start
/// that fits beside the evictor is still served. Only the rest is pledged.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_dynamic_victim_is_pledged_for_what_its_evictor_does_not_cover() {
    let card = Card::new(vec![service("evictor", 16, 60), service("small", 8, 30)]).await;
    card.add_dynamic("comfy", 2, 20, 40).await;
    card.start("comfy").await;
    card.observe("comfy", 10).await;
    let busy = card.keep_busy("comfy");
    let evictor = card.request("evictor").await;
    let pledged = |card: &Card| (card.pledged_gib("comfy"), card.pledged_gib("evictor"));
    assert_eq!(pledged(&card), (0, 16));

    card.observe("comfy", 10).await;
    assert_eq!(pledged(&card), (0, 16), "10 GiB, all of it taken over");
    card.observe("comfy", 14).await;
    assert_eq!(pledged(&card), (0, 16), "grew into the rest of the claim");
    *card.h.state.snapshot.write() = snapshot_with_used(14 * GIB);
    card.request("small").await.await.unwrap().unwrap();
    card.observe("comfy", 18).await;
    assert_eq!(pledged(&card), (2, 16), "grew 2 GiB past the claim");

    drop(busy);
    evictor.await.unwrap().unwrap();
    card.handle("small")
        .begin_drain(DrainReason::UserKilled)
        .await;
    // The next run owes the evictor nothing. The pause lets the resolver see
    // that the last one is over.
    tokio::time::sleep(Duration::from_secs(5)).await;
    card.start("comfy").await;
    card.observe("comfy", 6).await;
    assert_eq!(pledged(&card), (6, 16));
    card.finish(&["comfy", "evictor"]).await;
}

/// Only the evictions a start waits for stop its clock. One that goes on
/// beside the peer that really blocks it is no reason to wait longer.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_eviction_elsewhere_does_not_extend_the_wait_for_a_busy_peer() {
    let card = Card::new(vec![
        service("busy", 14, 60),
        service("victim", 2, 40),
        service("evictor", 9, 60),
        service("blocked", 10, 60),
    ])
    .await;
    card.start("victim").await;
    card.start("busy").await;
    let busy = card.keep_busy("busy");
    let busy_victim = card.keep_busy("victim");
    let evictor = card.request("evictor").await;
    assert_eq!(card.state_of("victim"), ServiceState::Draining);

    let blocked = card.request("blocked").await;
    let refused = tokio::time::timeout(Duration::from_secs(15), blocked)
        .await
        .expect("the grace should run out")
        .unwrap()
        .unwrap_err();
    assert!(refused.contains("Blocked"), "{refused}");
    assert!(refused.contains("busy"), "{refused}");

    drop((busy, busy_victim));
    evictor.await.unwrap().unwrap();
    card.finish(&["busy", "evictor"]).await;
}

/// The same when the start could evict someone, but not enough. The peer that
/// can be evicted must not hide the one that cannot.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_busy_peer_is_named_even_if_another_could_be_evicted() {
    let card = Card::new(vec![
        service("busy", 12, 60),
        service("victim", 2, 40),
        service("evictable", 2, 40),
        service("evictor", 10, 60),
        service("blocked", 8, 60),
    ])
    .await;
    for name in ["victim", "evictable", "busy"] {
        card.start(name).await;
    }
    let busy = card.keep_busy("busy");
    let busy_victim = card.keep_busy("victim");
    let evictor = card.request("evictor").await;
    assert_eq!(card.state_of("victim"), ServiceState::Draining);
    assert_eq!(card.state_of("evictable"), ServiceState::Running);

    let blocked = card.request("blocked").await;
    let refused = tokio::time::timeout(Duration::from_secs(15), blocked)
        .await
        .expect("the grace should run out")
        .unwrap()
        .unwrap_err();
    assert!(refused.contains("Blocked"), "{refused}");
    assert!(refused.contains("busy\""), "{refused}");

    drop((busy, busy_victim));
    evictor.await.unwrap().unwrap();
    card.finish(&["busy", "evictable", "evictor"]).await;
}

/// An eviction is worth waiting for only if it can help. `holder` outranks the
/// start and keeps too much of GPU 0 for it, however the eviction ends, on that
/// GPU or on another. The start is refused at once, whether or not it could
/// evict someone itself, and whether the packer or the config places it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_an_eviction_cannot_help_is_refused_at_once() {
    for case in 0..8 {
        let [other_gpu, evictable, fixed] = [1, 2, 4].map(|bit| case & bit != 0);
        let case = format!("other_gpu: {other_gpu}, evictable: {evictable}, fixed: {fixed}");
        let [mut victim, mut evictor] = if other_gpu {
            [service("victim", 14, 40), service("evictor", 14, 60)]
        } else {
            [service("victim", 2, 40), service("evictor", 9, 60)]
        };
        if other_gpu {
            for svc in [&mut victim, &mut evictor] {
                svc.gpu_allow = vec![1];
                // Its child is not on the simulated GPU 0.
                if let TemplateConfig::Command(command) = &mut svc.template_config {
                    command.command.truncate(1);
                }
            }
        }
        let mut start = service("start", 12, 60);
        if fixed {
            start.template_config = minimal_llama_service("start", 0).template_config;
            start.allocation_mode = AllocationMode::None;
            start.placement_override = BTreeMap::from([(DeviceSlot::Gpu(0), 12 * 1024)]);
        }
        let holder = service("holder", 14, 70);
        let idle = service("idle", 1, 40);
        let card = Card::new(vec![victim, evictor, start, holder, idle]).await;

        card.start("victim").await;
        card.start("holder").await;
        let mut running = vec!["holder", "evictor"];
        if evictable {
            card.start("idle").await;
            running.push("idle");
        }
        let busy_holder = card.keep_busy("holder");
        let busy_victim = card.keep_busy("victim");
        let evictor = card.request("evictor").await;
        assert_eq!(card.state_of("victim"), ServiceState::Draining, "{case}");

        let start = card.request("start").await;
        let refused = tokio::time::timeout(Duration::from_secs(1), start)
            .await
            .unwrap_or_else(|_| panic!("waits for the drain: {case}"));
        let refused = refused.unwrap().unwrap_err();
        assert!(
            refused.contains("InsufficientCapacity"),
            "{refused}: {case}"
        );

        drop((busy_holder, busy_victim));
        evictor.await.unwrap().unwrap();
        card.finish(&running).await;
    }
}

/// A victim with more memory than its evictor takes is still a peer to wait
/// for. It is leaving, so the wait beside its evictor costs no grace either.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn waiting_for_an_evictor_and_its_victim_costs_no_grace() {
    let mut victim = service("victim", 20, 60);
    victim.stop_grace_ms = 30_000;
    let card = Card::new(vec![
        victim,
        service("evictor", 14, 60),
        service("next", 12, 60),
    ])
    .await;
    card.h.process_spawner.set_ignore_sigterm(true);
    card.start("victim").await;
    card.h.process_spawner.set_ignore_sigterm(false);
    let evictor = card.request("evictor").await;
    let next = card.request("next").await;

    tokio::time::sleep(Duration::from_secs(20)).await;
    assert_eq!(card.state_of("victim"), ServiceState::Draining);
    assert!(!next.is_finished(), "gave up during the drain");
    evictor.await.unwrap().unwrap();
    next.await.unwrap().unwrap();
    card.finish(&["next"]).await;
}

/// Reserve `gib` GiB of GPU 0 without waiting for the evictions.
async fn reserve(card: &Card, gib: u64) -> i64 {
    let request = serde_json::json!({ "devices": { "gpu:0": gib * GIB }, "wait": false });
    let request = serde_json::from_value(request).unwrap();
    let placed = ananke::reservations::create(&card.h.state, request).await;
    placed.unwrap().reservation.id
}

/// A reservation that is removed gives its victims their pledges back while
/// they are still stopping. It may have covered more than it took, for a
/// dynamic victim to grow into, and has to withdraw all of that: the victim's
/// pledge follows its use, less what is still said to be covered.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_dynamic_victim_is_pledged_in_full_again_once_a_reservation_is_removed() {
    let card = Card::new(vec![]).await;
    card.add_dynamic("comfy", 2, 20, 40).await;
    card.start("comfy").await;
    card.observe("comfy", 10).await;
    let busy = card.keep_busy("comfy");
    let id = reserve(&card, 16).await;
    card.observe("comfy", 12).await;
    assert_eq!(card.pledged_gib("comfy"), 0, "12 GiB, within the 16");

    ananke::reservations::remove(&card.h.state, id)
        .await
        .unwrap();
    assert_eq!(card.pledged_gib("comfy"), 10, "what was taken is back");
    card.observe("comfy", 14).await;
    assert_eq!(card.pledged_gib("comfy"), 14, "and nothing covers the rest");

    drop(busy);
    wait_until("comfy to be gone", || !card.holds("comfy")).await;
    card.finish(&[]).await;
}

/// Removing one of two reservations that evict the same service leaves the
/// other's cover alone.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_victim_stays_covered_by_the_reservation_that_remains() {
    let card = Card::new(vec![]).await;
    card.add_dynamic("comfy", 2, 20, 40).await;
    card.start("comfy").await;
    card.observe("comfy", 18).await;
    let busy = card.keep_busy("comfy");
    let first = reserve(&card, 8).await;
    let second = reserve(&card, 8).await;
    assert_eq!(card.pledged_gib("comfy"), 2);

    ananke::reservations::remove(&card.h.state, first)
        .await
        .unwrap();
    card.observe("comfy", 18).await;
    assert_eq!(card.pledged_gib("comfy"), 10, "8 of 18 GiB are covered");

    ananke::reservations::remove(&card.h.state, second)
        .await
        .unwrap();
    card.observe("comfy", 18).await;
    assert_eq!(card.pledged_gib("comfy"), 18);

    drop(busy);
    wait_until("comfy to be gone", || !card.holds("comfy")).await;
    card.finish(&[]).await;
}

/// A start that is making room has no run yet, but its pledge stands for what
/// its victim still uses. It keeps that pledge when a reservation evicts it, so
/// removing the reservation leaves the victim's memory spoken for.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_evicted_while_making_room_keeps_its_victims_memory_pledged() {
    let card = Card::new(vec![
        service("victim", 14, 40),
        service("starter", 14, 60),
        service("newcomer", 20, 50),
    ])
    .await;
    card.start("victim").await;
    let busy = card.keep_busy("victim");
    let starter = card.request("starter").await;
    assert_eq!(
        card.pledged_gib("victim"),
        0,
        "`starter` took all of it over"
    );

    let id = reserve(&card, 20).await;
    assert_eq!(card.pledged_gib("starter"), 14);
    ananke::reservations::remove(&card.h.state, id)
        .await
        .unwrap();
    assert_eq!(card.pledged_gib("starter"), 14);

    // The devices were last sampled before `victim` filled its memory, so
    // only the pledges can show that `newcomer` does not fit.
    *card.h.state.snapshot.write() = snapshot_with_used(0);
    let newcomer = card.request("newcomer").await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_ne!(card.state_of("newcomer"), ServiceState::Running);

    drop(busy);
    starter.await.unwrap().unwrap_err();
    wait_until("the evictions to end", || {
        !card.holds("victim") && !card.holds("starter")
    })
    .await;
    if newcomer.await.unwrap().is_err() {
        card.start("newcomer").await;
    }
    card.finish(&["newcomer"]).await;
}

/// A service that a reservation evicts is on its way out for that reservation,
/// so another may grow into what will be left beside the two of them.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn growth_beside_a_reservation_does_not_wait_for_its_victim() {
    let card = Card::new(vec![service("victim", 18, 40)]).await;
    card.add_dynamic("comfy", 2, 20, 50).await;
    card.start("victim").await;
    card.start("comfy").await;
    card.observe("comfy", 2).await;
    let busy = card.keep_busy("victim");
    let id = reserve(&card, 10).await;
    wait_until("the victim to drain", || {
        card.state_of("victim") == ServiceState::Draining
    })
    .await;
    assert_eq!(card.pledged_gib("victim"), 8, "10 of 18 GiB are taken over");

    card.observe("comfy", 14).await;
    assert_eq!(card.state_of("comfy"), ServiceState::Running);
    drop(busy);
    wait_until("the victim to be gone", || !card.holds("victim")).await;
    card.observe("comfy", 14).await;
    assert_eq!(card.state_of("comfy"), ServiceState::Running);

    card.observe("comfy", 15).await;
    wait_until("comfy to be stopped", || !card.holds("comfy")).await;
    ananke::reservations::remove(&card.h.state, id)
        .await
        .unwrap();
    card.finish(&[]).await;
}

/// A queued start waits for an eviction only if it can help. A reservation
/// placed meanwhile can take the memory that made the wait worthwhile.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_reservation_that_takes_what_a_queued_start_waits_for_ends_the_wait() {
    let card = Card::new(vec![
        service("victim", 10, 40),
        service("evictor", 16, 60),
        service("next", 12, 60),
    ])
    .await;
    card.start("victim").await;
    let busy = card.keep_busy("victim");
    let evictor = card.request("evictor").await;
    let next = card.request("next").await;
    tokio::time::sleep(Duration::from_secs(30)).await;
    assert!(
        !next.is_finished(),
        "`evictor` can be evicted once it is up"
    );

    let id = reserve(&card, 20).await;
    let refused = tokio::time::timeout(Duration::from_secs(1), next)
        .await
        .expect("nothing is left to wait for")
        .unwrap()
        .unwrap_err();
    assert!(refused.contains("weights do not fit"), "{refused}");

    drop(busy);
    evictor.await.unwrap().unwrap_err();
    ananke::reservations::remove(&card.h.state, id)
        .await
        .unwrap();
    card.finish(&[]).await;
}

/// The other way round: `busy` still is, but once the reservation is gone it
/// no longer stands in the way.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_queued_start_is_served_once_a_reservation_is_removed() {
    let card = Card::new(vec![service("busy", 8, 60), service("next", 10, 60)]).await;
    card.start("busy").await;
    let busy = card.keep_busy("busy");
    let id = reserve(&card, 12).await;
    let next = card.request("next").await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(!next.is_finished());

    ananke::reservations::remove(&card.h.state, id)
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(1), next)
        .await
        .expect("there is room beside `busy`")
        .unwrap()
        .unwrap();
    drop(busy);
    card.finish(&["busy", "next"]).await;
}

/// `late` fits beside the reservation once the service evicted for it is gone.
/// Nobody it could wait for is making room, so it is told within the grace what
/// it waits for, unless it outranks that service and may evict it as well.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_does_not_outwait_the_grace_for_a_reservations_victim() {
    for (priority, outranks) in [(40, false), (60, true)] {
        let card = Card::new(vec![
            service("victim", 20, 40),
            service("late", 8, priority),
        ])
        .await;
        card.start("victim").await;
        let busy = card.keep_busy("victim");
        let id = reserve(&card, 14).await;
        let late = card.request("late").await;
        tokio::time::sleep(Duration::from_secs(15)).await;
        assert_eq!(late.is_finished(), !outranks, "priority {priority}");
        drop(busy);
        if outranks {
            late.await.unwrap().unwrap();
        } else {
            let refused = late.await.unwrap().unwrap_err();
            assert!(refused.contains("Blocked"), "{refused}");
            assert!(refused.contains("victim"), "{refused}");
            wait_until("the victim to be gone", || !card.holds("victim")).await;
            card.start("late").await;
        }
        ananke::reservations::remove(&card.h.state, id)
            .await
            .unwrap();
        card.finish(&["late"]).await;
    }
}
