//! Scenarios for two persistent services that do not fit together. The
//! background watcher re-ensures whichever one is dormant every few seconds,
//! so if its ensure could evict an equal, the two would replace each other
//! for as long as the daemon runs. It may evict a persistent peer only at a
//! strictly lower priority. A user's start keeps the wider rule and replaces
//! an idle equal.
#![cfg(feature = "test-fakes")]

mod common;

use std::{sync::Arc, time::Duration};

use ananke::{
    config::{DeviceSlot, EffectiveConfig, Lifecycle, ServiceConfig},
    supervise::{
        EnsureFailure, EnsureOutcome, EnsureResponse, EnsureSource, PersistentWatchDeps,
        StartOutcome, SupervisorHandle, await_ensure, drain::DrainReason, persistent_watcher,
        state::ServiceState,
    },
};
use ananke_api::events::Event;
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot};
use ananke_proxy::InflightGuard;
use common::{TestHarness, build_harness, minimal_llama_service};
use smol_str::SmolStr;

const GIB: u64 = 1024 * 1024 * 1024;

/// A service pledging 10 GiB of host RAM.
fn service(name: &str, lifecycle: Lifecycle, priority: u8) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_override.clear();
    svc.placement_override.insert(DeviceSlot::Cpu, 10 * 1024);
    svc.lifecycle = lifecycle;
    svc.priority = priority;
    svc
}

/// A harness on a host with `gib` GiB of RAM, all free.
async fn harness(services: Vec<ServiceConfig>, gib: u64) -> TestHarness {
    let h = build_harness(services).await;
    *h.state.snapshot.write() = DeviceSnapshot {
        gpus: Vec::new(),
        cpu: Some(CpuSnapshot {
            total_bytes: gib * GIB,
            available_bytes: gib * GIB,
        }),
        taken_at_ms: 0,
    };
    h
}

fn handle(h: &TestHarness, name: &str) -> Arc<SupervisorHandle> {
    h.state.registry.get(name).unwrap()
}

fn running(h: &TestHarness, name: &str) -> bool {
    handle(h, name).peek_state() == ServiceState::Running
}

/// Ensure `name` and report whether it ended up running.
async fn start(h: &TestHarness, name: &str, source: EnsureSource) -> bool {
    match handle(h, name).ensure(source).await.unwrap() {
        EnsureResponse::AlreadyRunning => true,
        EnsureResponse::Waiting { mut rx } => {
            let outcome = tokio::time::timeout(Duration::from_secs(30), rx.recv()).await;
            matches!(outcome.unwrap().unwrap(), StartOutcome::Ok)
        }
        EnsureResponse::QueueFull | EnsureResponse::Unavailable(_) => false,
    }
}

/// Replace the daemon's services, as a config reload does. A service that
/// starts afterwards takes its port from here, so it has to be one of the echo
/// server's, as it is for the services that the harness started with.
fn reload(h: &TestHarness, mut services: Vec<ServiceConfig>, changed: &[&str]) {
    for svc in &mut services {
        svc.private_port = h.new_echo_port();
    }
    let daemon = h.state.config.effective().daemon.clone();
    h.state
        .config
        .swap_effective_for_test(EffectiveConfig { daemon, services });
    h.state.events.publish(Event::ConfigReloaded {
        at_ms: 0,
        changed_services: changed.iter().map(SmolStr::new).collect(),
    });
}

/// Wait for `condition`, which other tasks bring about.
async fn until(what: &str, condition: impl Fn() -> bool) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_watcher_does_not_swap_equal_persistent_services() {
    let h = harness(
        vec![
            service("first", Lifecycle::Persistent, 50),
            service("second", Lifecycle::Persistent, 50),
        ],
        30,
    )
    .await;
    for name in ["first", "second"] {
        assert!(start(&h, name, EnsureSource::BackgroundWatcher).await);
    }

    // A reservation leaves room for one of the two.
    ananke::reservations::create(
        &h.state,
        serde_json::from_value(serde_json::json!({ "devices": { "cpu": 15 * GIB } })).unwrap(),
    )
    .await
    .unwrap();
    let (up, down) = match (running(&h, "first"), running(&h, "second")) {
        (true, false) => ("first", "second"),
        (false, true) => ("second", "first"),
        both => panic!("one service should have been evicted: {both:?}"),
    };

    for tick in 0..3 {
        assert!(
            !start(&h, down, EnsureSource::BackgroundWatcher).await,
            "tick {tick}: {down} replaced {up}"
        );
        assert!(running(&h, up), "tick {tick}: {up} was evicted");
    }

    // The operator can still choose the other one.
    assert!(start(&h, down, EnsureSource::UserRequest).await);
    assert!(!running(&h, up));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_config_edit_that_raises_the_priority_lets_the_watcher_swap_once() {
    let first = service("first", Lifecycle::Persistent, 50);
    let h = harness(
        vec![first.clone(), service("second", Lifecycle::Persistent, 50)],
        15,
    )
    .await;
    assert!(start(&h, "first", EnsureSource::BackgroundWatcher).await);

    let raised = service("second", Lifecycle::Persistent, 60);
    reload(&h, vec![first, raised], &["second"]);
    assert!(start(&h, "second", EnsureSource::BackgroundWatcher).await);
    assert!(!start(&h, "first", EnsureSource::BackgroundWatcher).await);
    assert!(running(&h, "second"));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_restart_after_a_config_edit_takes_its_memory_back() {
    let services = vec![
        service("edited", Lifecycle::Persistent, 50),
        service("other", Lifecycle::Persistent, 50),
    ];
    let h = harness(services.clone(), 15).await;
    assert!(start(&h, "edited", EnsureSource::BackgroundWatcher).await);

    // A restart drains the service and starts it again. The watcher's tick
    // falls between the two and gives the memory to the other service.
    reload(&h, services, &["edited"]);
    handle(&h, "edited")
        .begin_drain(DrainReason::UserKilled)
        .await;
    assert!(start(&h, "other", EnsureSource::BackgroundWatcher).await);
    assert!(start(&h, "edited", EnsureSource::UserRequest).await);
    assert!(!running(&h, "other"));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_persistent_service_replaced_in_the_config_gives_way_to_its_successor() {
    let h = harness(vec![service("old", Lifecycle::Persistent, 50)], 15).await;
    assert!(start(&h, "old", EnsureSource::BackgroundWatcher).await);

    let mut successor = service("new", Lifecycle::Persistent, 50);
    successor.port = common::free_port();
    reload(&h, vec![successor], &["new", "old"]);
    until("the reload settles", || {
        h.state.registry.get("new").is_some() && !h.state.allocations.lock().contains_key("old")
    })
    .await;
    assert!(start(&h, "new", EnsureSource::BackgroundWatcher).await);

    handle(&h, "new").shutdown().await;
    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_user_who_joins_a_start_the_watcher_queued_gets_the_users_rule() {
    let mut leaving = service("leaving", Lifecycle::OnDemand, 50);
    leaving.max_request_duration_ms = 600_000;
    leaving.drain_timeout_ms = 0;
    let h = harness(
        vec![
            leaving,
            service("up", Lifecycle::Persistent, 50),
            service("down", Lifecycle::Persistent, 50),
        ],
        20,
    )
    .await;
    for name in ["leaving", "up"] {
        assert!(start(&h, name, EnsureSource::UserRequest).await, "{name}");
    }

    // The watcher parks `down` until `leaving` has drained, which the guard
    // prevents.
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("leaving")));
    let draining = tokio::spawn({
        let leaving = handle(&h, "leaving");
        async move { leaving.begin_drain(DrainReason::UserKilled).await }
    });
    until("leaving is draining", || {
        handle(&h, "leaving").peek_state() == ServiceState::Draining
    })
    .await;
    let parked = handle(&h, "down")
        .ensure(EnsureSource::BackgroundWatcher)
        .await
        .unwrap();
    assert!(matches!(parked, EnsureResponse::Waiting { .. }));

    // The user may replace `up`, an idle equal, and need not wait.
    assert!(start(&h, "down", EnsureSource::UserRequest).await);
    assert!(!running(&h, "up"));

    drop(guard);
    draining.await.unwrap();
    h.cleanup().await;
}

/// A host with room for two of `beta`, `gamma`, and `delta`. `beta` runs on the
/// port that the config fixes for `gamma`.
async fn harness_with_a_taken_port(delta: Lifecycle, priority: u8) -> TestHarness {
    let h = harness(
        vec![
            service("beta", Lifecycle::Persistent, 60),
            service("gamma", Lifecycle::Persistent, 50),
            service("delta", delta, priority),
        ],
        25,
    )
    .await;
    for name in ["beta", "delta"] {
        assert!(start(&h, name, EnsureSource::UserRequest).await, "{name}");
    }
    let mut services = h.state.config.effective().services.clone();
    services[1].private_port = services[0].private_port;
    common::reload(&h, services, &[]);
    h
}

/// Request `gamma`, and return why it did not start.
async fn refusal(h: &TestHarness) -> String {
    let outcome = await_ensure(&handle(h, "gamma"), Duration::from_secs(600)).await;
    match outcome {
        EnsureOutcome::Failed(EnsureFailure::StartFailed(reason)) => reason,
        EnsureOutcome::Failed(other) => panic!("gamma: {other:?}"),
        EnsureOutcome::Ready { .. } => panic!("gamma started"),
    }
}

/// `gamma` could have `delta`'s memory, but not the port.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_whose_port_is_taken_evicts_nobody() {
    let h = harness_with_a_taken_port(Lifecycle::Persistent, 40).await;
    let (_shutdown, stopped) = tokio::sync::watch::channel(false);
    let watcher = tokio::spawn(persistent_watcher::run_loop(
        PersistentWatchDeps {
            config: h.state.config.clone(),
            registry: h.state.registry.clone(),
        },
        stopped,
    ));

    let reason = refusal(&h).await;
    assert!(reason.contains("is in use by service beta"), "{reason}");
    tokio::time::sleep(Duration::from_secs(600)).await;
    assert!(running(&h, "beta") && running(&h, "delta"));
    let started = h.process_spawner.children().len();
    assert_eq!(started, 2, "no service was started again");

    handle(&h, "beta")
        .begin_drain(DrainReason::UserKilled)
        .await;
    assert!(start(&h, "gamma", EnsureSource::UserRequest).await);
    watcher.abort();
    h.cleanup().await;
}

/// The queue plans a start again four times a second, which can change nothing
/// about the port.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_queued_start_whose_port_is_taken_gives_up() {
    let h = harness_with_a_taken_port(Lifecycle::OnDemand, 50).await;
    let _beta = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("beta")));
    let delta = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("delta")));
    let queued = async {
        let since = tokio::time::Instant::now();
        (refusal(&h).await, since.elapsed())
    };
    let release = async {
        tokio::time::sleep(Duration::from_secs(5)).await;
        drop(delta);
    };
    let ((reason, waited), ()) = tokio::join!(queued, release);
    assert!(reason.contains("is in use by service beta"), "{reason}");
    assert!(waited < Duration::from_secs(8), "{waited:?}");
    assert!(running(&h, "delta"));
    h.cleanup().await;
}

/// `beta` is stopping, but a request can hold that up for minutes. Until it is
/// over, `delta` keeps its memory, and `gamma` answers its own commands.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_whose_port_is_yet_to_be_left_evicts_nobody() {
    let h = harness_with_a_taken_port(Lifecycle::OnDemand, 40).await;
    let busy = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("beta")));
    let beta = handle(&h, "beta");
    let stop = beta.begin_drain(DrainReason::UserKilled);
    let retry = async {
        tokio::time::sleep(Duration::from_millis(1)).await;
        let since = tokio::time::Instant::now();
        let reason = refusal(&h).await;
        assert!(reason.contains("is in use by service beta"), "{reason}");
        handle(&h, "gamma").disable().await;
        handle(&h, "gamma").enable().await;
        assert!(since.elapsed() < Duration::from_secs(1));
        assert_eq!(beta.peek_state(), ServiceState::Draining);
        assert!(running(&h, "delta"));
        drop(busy);
    };
    tokio::join!(stop, retry);

    assert!(start(&h, "gamma", EnsureSource::UserRequest).await);
    assert_eq!(h.process_spawner.children().len(), 3);
    h.cleanup().await;
}

/// The port comes free along with the memory.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_can_evict_the_service_on_its_port() {
    let h = harness_with_a_taken_port(Lifecycle::OnDemand, 40).await;
    handle(&h, "delta")
        .begin_drain(DrainReason::UserKilled)
        .await;
    *h.state.snapshot.write() = DeviceSnapshot {
        gpus: Vec::new(),
        cpu: Some(CpuSnapshot {
            total_bytes: 15 * GIB,
            available_bytes: 15 * GIB,
        }),
        taken_at_ms: 0,
    };
    assert!(start(&h, "gamma", EnsureSource::UserRequest).await);
    assert!(!running(&h, "beta"));
    h.cleanup().await;
}
