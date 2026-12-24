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
    config::{AllocationMode, DeviceSlot, ServiceConfig},
    supervise::{EnsureOutcome, SupervisorHandle, await_ensure, state::ServiceState},
};
use ananke_proxy::InflightGuard;
use common::{
    TestHarness, build_harness,
    gpu::{GIB, GPU_TOTAL, gpu_service, live_vram, sample_now, spawn_on_demand_sampler},
    minimal_llama_service, wait_until,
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

    /// Keep a request in flight on `name`, which holds its drain open.
    fn keep_busy(&self, name: &str) -> InflightGuard {
        InflightGuard::new(self.h.state.inflight.counter(&SmolStr::new(name)))
    }

    /// Check that only `running` is up and pledged, and that the card was
    /// never shared by more than fits on it.
    async fn finish(self, running: &str) {
        assert_eq!(self.state_of(running), ServiceState::Running);
        let pledged: BTreeSet<SmolStr> = self.h.state.allocations.lock().keys().cloned().collect();
        assert_eq!(pledged, BTreeSet::from([SmolStr::new(running)]));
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
    card.finish("big").await;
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
    card.finish("big").await;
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
    card.finish("big").await;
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
    card.finish("big").await;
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
    card.finish("two").await;
}

/// An idle service can be evicted by one it outranks. If its own next request
/// is ahead of the drain in its mailbox, it must not evict the evictor in
/// turn: each would wait for the other to drain, forever. It waits until the
/// evictor has a child to stop, and then takes the card by rank.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_victim_that_outranks_its_evictor_does_not_deadlock_with_it() {
    let mut high = service("high", 14, 60);
    high.idle_timeout_ms = 5_000;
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
    card.finish("high").await;
}
