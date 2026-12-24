//! Integration test: how long services stay loaded, and when persistent ones
//! come back.
//!
//! Models used to unload too soon and persistent services to return too soon,
//! so a pause between two requests could hand a model's memory to a persistent
//! service, and the next request found it taken.
#![cfg(feature = "test-fakes")]

mod common;

use std::{sync::Arc, time::Duration};

use ananke::{
    api::management,
    config::{DeviceSlot, EffectiveConfig, Lifecycle, ServiceConfig},
    reservations,
    supervise::{
        EnsureOutcome, SupervisorHandle, await_ensure, drain::DrainReason, persistent_watcher,
        state::ServiceState,
    },
};
use ananke_api::{
    events::Event,
    reservations::CreateReservationRequest,
    services::detail::{ReturnWait, ServiceDetail},
};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot};
use ananke_proxy::InflightGuard;
use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use common::{TestHarness, build_harness_with_snapshot, minimal_llama_service, wait_until};
use tokio::time::{Instant, sleep};
use tower::util::ServiceExt;

const MINUTE: Duration = Duration::from_secs(60);
const HOUR: Duration = Duration::from_secs(3600);

/// How long after it may return a persistent service is back: the watcher's
/// tick, and the start itself.
const SLACK: Duration = Duration::from_secs(8);

/// A service that takes most of the memory `harness` has.
fn service(name: &str) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_override = [(DeviceSlot::Cpu, 10 * 1024)].into();
    svc
}

/// A persistent service, and an on-demand one that may displace it and unloads
/// after ten minutes without a request.
fn resident_and_visitor() -> Vec<ServiceConfig> {
    let mut resident = service("resident");
    resident.lifecycle = Lifecycle::Persistent;
    let mut visitor = service("visitor");
    visitor.priority = resident.priority + 1;
    visitor.idle_timeout_ms = Some(600_000);
    vec![resident, visitor]
}

/// A daemon with room for one `service` at a time, and its persistent watcher.
async fn harness(services: Vec<ServiceConfig>) -> (TestHarness, Vec<Arc<SupervisorHandle>>) {
    let snapshot = DeviceSnapshot {
        gpus: Vec::new(),
        cpu: Some(CpuSnapshot {
            total_bytes: 15 << 30,
            available_bytes: 15 << 30,
        }),
        taken_at_ms: 0,
    };
    let h = build_harness_with_snapshot(services, snapshot).await;
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let deps = h.state.persistent_watch_deps();
    tokio::spawn(async move {
        // Held here, so that the watcher runs for as long as the test does.
        let _stop = stop;
        persistent_watcher::run_loop(deps, stopped).await;
    });
    let handles = h.supervisors.clone();
    (h, handles)
}

fn set_return_delay(h: &TestHarness, delay: Duration) {
    let effective = h.state.config.effective();
    let mut daemon = effective.daemon.clone();
    daemon.persistent_return_delay_ms = delay.as_millis() as u64;
    h.state.config.swap_effective_for_test(EffectiveConfig {
        daemon,
        services: effective.services.clone(),
    });
}

/// Start the service as a client's request or an operator would.
async fn request(handle: &SupervisorHandle) {
    let outcome = await_ensure(handle, 10 * MINUTE).await;
    assert!(matches!(outcome, EnsureOutcome::Ready { .. }));
    assert_eq!(handle.peek_state(), ServiceState::Running);
}

/// Wait up to a day for the service to be loaded, or not to be, and return how
/// long that took.
async fn until_loaded(handle: &SupervisorHandle, loaded: bool) -> Duration {
    let since = Instant::now();
    while handle.peek_state().is_active() != loaded {
        assert!(since.elapsed() < 24 * HOUR, "{}", handle.name);
        sleep(Duration::from_millis(100)).await;
    }
    since.elapsed()
}

async fn return_wait(h: &TestHarness, name: &str) -> Option<ReturnWait> {
    // The watcher hears of a change of state after whoever made it.
    sleep(Duration::from_millis(10)).await;
    let request = Request::get(format!("/api/services/{name}"));
    let response = management::router(h.state.clone())
        .oneshot(request.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    let detail: ServiceDetail = serde_json::from_slice(&body).unwrap();
    detail.return_wait
}

fn assert_about(took: Duration, expected: Duration) {
    assert!(
        (expected..expected + SLACK).contains(&took),
        "took {took:?}, expected {expected:?}"
    );
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_never_times_out_stays_until_its_memory_is_needed() {
    let mut kept = service("kept");
    kept.idle_timeout_ms = None;
    // It yields even to a service that matters less.
    kept.priority = 60;
    let (h, handles) = harness(vec![kept, service("other")]).await;
    let [kept, other] = [&handles[0], &handles[1]];

    request(kept).await;
    sleep(24 * HOUR).await;
    assert_eq!(kept.peek_state(), ServiceState::Running);
    assert_eq!(h.process_spawner.children().len(), 1, "it never restarted");

    request(other).await;
    wait_until("the eviction", || !kept.peek_state().is_active()).await;
    h.cleanup().await;
}

/// A manual reservation outranks every service, so one that never times out
/// goes as well, once it has answered its requests. Its memory is then reserved
/// and not free, which is no failure of the persistent service that waits for
/// it: that is back as soon as the reservation is gone.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_never_times_out_gives_way_to_a_reservation() {
    // A failure would hold the persistent service back for 30 seconds at a
    // time, which one moment alone could miss.
    for moment in [0, 10, 20].map(Duration::from_secs) {
        let mut services = resident_and_visitor();
        services[1].idle_timeout_ms = None;
        services[1].max_request_duration_ms = 600_000;
        let (h, handles) = harness(services).await;
        let [resident, visitor] = [&handles[0], &handles[1]];
        request(visitor).await;
        sleep(12 * HOUR).await;

        let answering = InflightGuard::new(h.state.inflight.counter(&visitor.name));
        let wanted = CreateReservationRequest {
            devices: [("cpu".to_string(), 8 << 30)].into(),
            label: None,
            wait: Some(false),
        };
        let created = reservations::create(&h.state, wanted).await.unwrap();
        assert_eq!(created.evicted, ["visitor"]);
        sleep(MINUTE).await;
        assert!(visitor.peek_state().is_active(), "it is still answering");
        drop(answering);
        until_loaded(visitor, false).await;

        sleep(HOUR + moment).await;
        assert!(
            !resident.peek_state().is_active(),
            "there is no room for it"
        );
        reservations::remove(&h.state, created.reservation.id)
            .await
            .unwrap();
        assert_about(until_loaded(resident, true).await, Duration::ZERO);
        assert!(!visitor.peek_state().is_active(), "nobody asked for it");
        h.cleanup().await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_persistent_service_waits_after_the_last_on_demand_one_unloads() {
    let mut services = resident_and_visitor();
    let mut small = minimal_llama_service("small", 0);
    small.placement_override = [(DeviceSlot::Cpu, 100)].into();
    small.idle_timeout_ms = Some(120_000);
    services.push(small);
    let (h, handles) = harness(services).await;
    let [resident, visitor, small] = [&handles[0], &handles[1], &handles[2]];

    // The first start is the watcher's as well, and has nothing to wait for.
    assert_about(until_loaded(resident, true).await, Duration::ZERO);
    request(visitor).await;
    assert!(!resident.peek_state().is_active());
    until_loaded(visitor, false).await;

    // Another one comes and goes before the wait is over, which restarts it.
    sleep(4 * MINUTE).await;
    request(small).await;
    until_loaded(small, false).await;
    assert_about(until_loaded(resident, true).await, 5 * MINUTE);
    h.cleanup().await;
}

/// The service detail says what a persistent service waits for, rather than
/// showing it as idle and no more.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_detail_says_why_a_persistent_service_stays_away() {
    let (h, handles) = harness(resident_and_visitor()).await;
    let [resident, visitor] = [&handles[0], &handles[1]];
    until_loaded(resident, true).await;
    assert_eq!(return_wait(&h, "resident").await, None, "it is loaded");

    request(visitor).await;
    let waits = return_wait(&h, "resident").await;
    assert_eq!(waits, Some(ReturnWait::OnDemandLoaded));
    assert_eq!(return_wait(&h, "visitor").await, None, "it is on-demand");

    // The clock on the wall does not follow the paused one, so the time that the
    // detail names is as far off as the whole wait.
    let before = ananke_time::now_unix_ms();
    until_loaded(visitor, false).await;
    sleep(MINUTE).await;
    let expected = before + 300_000..=ananke_time::now_unix_ms() + 300_000;
    let waits = return_wait(&h, "resident").await;
    assert!(
        matches!(waits, Some(ReturnWait::Delay { until_ms }) if expected.contains(&until_ms)),
        "{waits:?} is not within {expected:?}"
    );

    // An operator who starts it need not wait, and there is nothing left to say.
    set_return_delay(&h, 30 * MINUTE);
    request(resident).await;
    assert_eq!(return_wait(&h, "resident").await, None);
    h.cleanup().await;
}

/// The watcher looks every five seconds, and this start is over sooner.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_displaced_it_and_failed_counts_too() {
    let (h, handles) = harness(resident_and_visitor()).await;
    let [resident, visitor] = [&handles[0], &handles[1]];
    until_loaded(resident, true).await;
    sleep(Duration::from_millis(500)).await;

    h.echo_state
        .unhealthy
        .store(true, std::sync::atomic::Ordering::Relaxed);
    let requested = Instant::now();
    let failing = tokio::spawn({
        let visitor = visitor.clone();
        async move { await_ensure(&visitor, MINUTE).await }
    });
    wait_until("the child", || visitor.peek().pid.is_some()).await;
    assert!(
        h.process_spawner
            .exit(visitor.peek().pid.unwrap() as u32, 1)
    );
    assert!(matches!(failing.await.unwrap(), EnsureOutcome::Failed(_)));
    assert!(
        requested.elapsed() < Duration::from_secs(4),
        "within a tick"
    );
    h.echo_state
        .unhealthy
        .store(false, std::sync::atomic::Ordering::Relaxed);

    assert!(!resident.peek_state().is_active());
    assert_about(until_loaded(resident, true).await, 5 * MINUTE);
    h.cleanup().await;
}

/// Four services for which there is no room together: `visitor` is on-demand, and
/// outranks the others, which are persistent. `busy` answers a request until the
/// returned guard is dropped, so `visitor` is a long time making room.
async fn visitor_making_room() -> (TestHarness, Vec<Arc<SupervisorHandle>>, InflightGuard) {
    let sized = |name: &str, gib: u64, priority: u8| {
        let mut svc = service(name);
        svc.placement_override = [(DeviceSlot::Cpu, gib * 1024)].into();
        svc.priority = priority;
        svc.lifecycle = Lifecycle::Persistent;
        svc.max_request_duration_ms = 600_000;
        svc.drain_timeout_ms = 0;
        svc
    };
    let mut visitor = sized("visitor", 11, 70);
    visitor.lifecycle = Lifecycle::OnDemand;
    visitor.idle_timeout_ms = Some(600_000);
    // For a process that a test makes ignore the signal to stop.
    visitor.stop_grace_ms = 200_000;
    let services = vec![
        sized("low", 3, 40),
        sized("busy", 6, 50),
        sized("small", 3, 60),
        visitor,
    ];
    let (h, handles) = harness(services).await;
    for resident in &handles[..3] {
        let running = || resident.peek_state() == ServiceState::Running;
        wait_until("the residents", running).await;
    }
    let answering = InflightGuard::new(h.state.inflight.counter(&"busy".into()));
    (h, handles, answering)
}

fn asked_for(handle: &Arc<SupervisorHandle>) -> tokio::task::JoinHandle<EnsureOutcome> {
    let handle = handle.clone();
    tokio::spawn(async move { await_ensure(&handle, 10 * MINUTE).await })
}

/// An on-demand start holds its memory while the services it displaces stop, and
/// is no less in use than a loaded one. The watcher used to bring back those that
/// had stopped, and to evict one of them again for another.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_is_making_room_keeps_them_away() {
    let (h, handles, answering) = visitor_making_room().await;
    let [low, busy, small, visitor] = [0, 1, 2, 3].map(|i| &handles[i]);
    let spawned = h.process_spawner.children().len();
    let asked = asked_for(visitor);
    until_loaded(low, false).await;
    until_loaded(small, false).await;
    sleep(2 * MINUTE).await;
    assert!(busy.peek_state().is_active(), "it is still answering");
    assert_eq!(visitor.peek_state(), ServiceState::Idle);
    assert_eq!(h.process_spawner.children().len(), spawned);

    drop(answering);
    assert!(matches!(asked.await.unwrap(), EnsureOutcome::Ready { .. }));
    until_loaded(visitor, false).await;
    assert_eq!(h.process_spawner.children().len(), spawned + 1);
    assert_about(until_loaded(small, true).await, 5 * MINUTE);
    h.cleanup().await;
}

/// It gives its memory up without ever having been loaded, because a manual
/// reservation takes it. Whoever asked for it may well ask again.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_loses_its_memory_while_making_room_counts_too() {
    let (h, handles, answering) = visitor_making_room().await;
    let [small, visitor] = [2, 3].map(|i| &handles[i]);
    let asked = asked_for(visitor);
    until_loaded(small, false).await;
    let wanted = CreateReservationRequest {
        devices: [("cpu".to_string(), 12 << 30)].into(),
        label: None,
        wait: Some(false),
    };
    let created = reservations::create(&h.state, wanted).await.unwrap();
    assert_eq!(created.evicted, ["visitor"]);
    drop(answering);
    assert!(matches!(asked.await.unwrap(), EnsureOutcome::Failed(_)));

    // Removing the reservation returns nothing to a service that has stopped,
    // and does not start the wait over.
    sleep(MINUTE).await;
    reservations::remove(&h.state, created.reservation.id)
        .await
        .unwrap();
    assert_about(until_loaded(small, true).await, 4 * MINUTE);
    h.cleanup().await;
}

/// A persistent service, an on-demand one that may displace it, and a small
/// persistent one that is on the port that the config fixes for the second.
async fn visitor_whose_port_is_taken() -> (TestHarness, Vec<Arc<SupervisorHandle>>) {
    let mut services = resident_and_visitor();
    let mut holder = minimal_llama_service("holder", 0);
    holder.lifecycle = Lifecycle::Persistent;
    // The visitor cannot get the port by evicting it.
    holder.priority = services[1].priority + 1;
    holder.placement_override = [(DeviceSlot::Cpu, 100)].into();
    holder.max_request_duration_ms = 600_000;
    services.push(holder);
    let (h, handles) = harness(services).await;
    let mut services = h.state.config.effective().services.clone();
    services[1].private_port = services[2].private_port;
    common::reload(&h, services, &[]);
    request(&handles[0]).await;
    request(&handles[2]).await;
    (h, handles)
}

/// A start that is refused because of its port has claimed no memory, so it has
/// none to give up, and displaces nobody. That is so whether the service on the
/// port stays or is stopping, which can take it minutes.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_is_refused_its_port_does_not_count() {
    let (h, handles) = visitor_whose_port_is_taken().await;
    let [resident, visitor, holder] = [&handles[0], &handles[1], &handles[2]];
    let answering = InflightGuard::new(h.state.inflight.counter(&holder.name));
    for stopping in [false, true] {
        if stopping {
            let holder = holder.clone();
            tokio::spawn(async move { holder.disable().await });
            sleep(Duration::from_secs(1)).await;
            assert_eq!(handles[2].peek_state(), ServiceState::Draining);
        }
        let refused = await_ensure(visitor, MINUTE).await;
        assert!(matches!(refused, EnsureOutcome::Failed(_)));
        assert!(resident.peek_state().is_active(), "stopping: {stopping}");

        resident.begin_drain(DrainReason::UserKilled).await;
        assert_eq!(return_wait(&h, "resident").await, None);
        assert_about(until_loaded(resident, true).await, Duration::ZERO);
    }
    drop(answering);
    until_loaded(holder, false).await;
    request(visitor).await;
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn only_the_background_waits() {
    let (h, handles) = harness(resident_and_visitor()).await;
    let [resident, visitor] = [&handles[0], &handles[1]];

    // Nothing on-demand has run, so there is nobody to wait for.
    until_loaded(resident, true).await;
    resident.begin_drain(DrainReason::UserKilled).await;
    assert_about(until_loaded(resident, true).await, Duration::ZERO);

    // A request does not wait for the watcher.
    request(visitor).await;
    until_loaded(visitor, false).await;
    let asked = Instant::now();
    request(resident).await;
    assert!(asked.elapsed() < Duration::from_secs(2));
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_wait_is_configurable_while_it_runs() {
    let (h, handles) = harness(resident_and_visitor()).await;
    let [resident, visitor] = [&handles[0], &handles[1]];
    set_return_delay(&h, 30 * MINUTE);
    request(visitor).await;
    until_loaded(visitor, false).await;
    assert_about(until_loaded(resident, true).await, 30 * MINUTE);

    request(visitor).await;
    until_loaded(visitor, false).await;
    sleep(MINUTE).await;
    assert!(!resident.peek_state().is_active());
    set_return_delay(&h, Duration::ZERO);
    assert_about(until_loaded(resident, true).await, Duration::ZERO);
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn nothing_returns_while_a_service_that_never_unloads_is_loaded() {
    let mut services = resident_and_visitor();
    services[1].idle_timeout_ms = None;
    // There is room for both, so only the rule keeps the persistent one away.
    services[1].placement_override = [(DeviceSlot::Cpu, 100)].into();
    let (h, handles) = harness(services).await;
    let [resident, visitor] = [&handles[0], &handles[1]];
    request(visitor).await;
    sleep(12 * HOUR).await;
    assert!(!resident.peek_state().is_active());

    visitor.begin_drain(DrainReason::UserKilled).await;
    assert_about(until_loaded(resident, true).await, 5 * MINUTE);
    h.cleanup().await;
}

/// The loop of a service that never times out, or not for hours, has nothing
/// to wake it, so an edit used to wait for the next request.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_new_idle_timeout_applies_to_a_service_that_is_loaded() {
    const NEW: Duration = Duration::from_secs(20 * 60);
    for (old, waited, left) in [
        // It has been idle for longer than it may be now.
        (None, HOUR, Duration::ZERO),
        // The new timeout counts from the last request, like the old one.
        (None, 5 * MINUTE, 15 * MINUTE),
        (Some(10 * HOUR), 5 * MINUTE, 15 * MINUTE),
    ] {
        let mut kept = service("kept");
        kept.idle_timeout_ms = old.map(|t: Duration| t.as_millis() as u64);
        kept.auto_restart.error_rate = None;
        let (h, handles) = harness(vec![kept]).await;
        request(&handles[0]).await;
        sleep(waited).await;
        assert_eq!(handles[0].peek_state(), ServiceState::Running);

        let mut services = h.state.config.effective().services.clone();
        services[0].idle_timeout_ms = Some(NEW.as_millis() as u64);
        common::reload(&h, services, &[]);
        assert_about(until_loaded(&handles[0], false).await, left);
        h.cleanup().await;
    }
}

/// Whoever was using a model that is taken out of the config, or renamed, may
/// carry on with it under another name.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removing_a_loaded_on_demand_service_counts_too() {
    for renamed in [false, true] {
        let (h, handles) = harness(resident_and_visitor()).await;
        let [resident, visitor] = [&handles[0], &handles[1]];
        request(visitor).await;
        // Its start counts as well, so let more than the wait pass since then.
        sleep(8 * MINUTE).await;
        assert_eq!(visitor.peek_state(), ServiceState::Running);
        assert!(!resident.peek_state().is_active());

        let mut services = h.state.config.effective().services.clone();
        let mut changed = vec!["visitor"];
        if renamed {
            services[1].name = "guest".into();
            changed.insert(0, "guest");
        } else {
            services.pop();
        }
        common::reload(&h, services, &changed);
        assert_about(until_loaded(resident, true).await, 5 * MINUTE);
        assert!(h.state.registry.get("visitor").is_none());
        h.cleanup().await;
    }
}

/// A reload takes a removed service out of the registry at once. It keeps its
/// memory until it has stopped, which can take longer than the whole wait, whether
/// it is loaded or still making room.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_removed_service_counts_until_it_has_stopped() {
    for (loaded, renamed) in [(false, false), (false, true), (true, false), (true, true)] {
        let case = format!("loaded: {loaded}, renamed: {renamed}");
        let (h, handles, answering) = visitor_making_room().await;
        let [small, visitor] = [2, 3].map(|i| &handles[i]);
        set_return_delay(&h, MINUTE);
        h.process_spawner.set_ignore_sigterm(loaded);
        let mut answering = Some(answering);
        let asked = asked_for(visitor);
        until_loaded(small, false).await;
        if loaded {
            answering = None;
            assert!(matches!(asked.await.unwrap(), EnsureOutcome::Ready { .. }));
            h.process_spawner.set_ignore_sigterm(false);
        }
        // Its start counts as well, so let more than the wait pass since then.
        sleep(2 * MINUTE).await;
        assert_eq!(visitor.peek_state().is_active(), loaded, "{case}");

        let mut services = h.state.config.effective().services.clone();
        let mut changed = vec!["visitor"];
        if renamed {
            services[3].name = "guest".into();
            changed.insert(0, "guest");
        } else {
            services.pop();
        }
        common::reload(&h, services, &changed);
        sleep(3 * MINUTE).await;
        let holds_memory = || h.state.allocations.lock().contains_key("visitor");
        assert!(h.state.registry.get("visitor").is_none(), "{case}");
        assert!(holds_memory(), "the premise of this test; {case}");
        assert!(!small.peek_state().is_active(), "{case}");
        let waits = return_wait(&h, "small").await;
        assert_eq!(waits, Some(ReturnWait::OnDemandLoaded), "{case}");

        drop(answering);
        wait_until("the removed service to stop", || !holds_memory()).await;
        assert_about(until_loaded(small, true).await, MINUTE);
        h.cleanup().await;
    }
}

/// Nobody is left to release such a pledge, so it would keep them away for good.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_pledge_without_a_supervisor_does_not_count() {
    for removed in [false, true] {
        let mut services = resident_and_visitor();
        services[1].placement_override = [(DeviceSlot::Cpu, 100)].into();
        let (h, handles) = harness(services).await;
        let [resident, visitor] = [&handles[0], &handles[1]];
        request(visitor).await;
        resident.begin_drain(DrainReason::UserKilled).await;
        visitor.shutdown().await;
        // As if it had ended without giving its memory back.
        let pledge = [(DeviceSlot::Cpu, 100)].into();
        h.state.allocations.lock().insert("visitor".into(), pledge);
        h.state.events.publish(Event::AllocationChanged {
            service: "visitor".into(),
            reservations: [("cpu".to_string(), 100 << 20)].into(),
            at_ms: 0,
        });
        sleep(Duration::from_secs(1)).await;
        if removed {
            let mut services = h.state.config.effective().services.clone();
            services.pop();
            common::reload(&h, services, &["visitor"]);
        }
        assert_about(
            until_loaded(resident, true).await,
            5 * MINUTE - Duration::from_secs(1),
        );
        assert!(h.state.allocations.lock().contains_key("visitor"));
        h.cleanup().await;
    }
}

/// Nobody was using a model there, so taking a persistent service out of the
/// config, or renaming it, is no reason to keep the others away.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removing_a_persistent_service_does_not_count() {
    for renamed in [false, true] {
        let mut resident = service("resident");
        resident.lifecycle = Lifecycle::Persistent;
        let mut other = minimal_llama_service("other", 0);
        other.lifecycle = Lifecycle::Persistent;
        other.placement_override = [(DeviceSlot::Cpu, 100)].into();
        let (h, handles) = harness(vec![resident, other]).await;
        let [resident, other] = [&handles[0], &handles[1]];
        until_loaded(resident, true).await;
        until_loaded(other, true).await;

        let mut services = h.state.config.effective().services.clone();
        let mut changed = vec!["other"];
        if renamed {
            services[1].name = "another".into();
            changed.insert(0, "another");
        } else {
            services.pop();
        }
        common::reload(&h, services, &changed);
        until_loaded(other, false).await;
        resident.begin_drain(DrainReason::UserKilled).await;
        assert_about(until_loaded(resident, true).await, Duration::ZERO);
        h.cleanup().await;
    }
}

/// Whoever holds the other end of the shutdown signal can go away without giving
/// it. The loop used to spin on that, and never came to its events or its ticks.
/// On a thread of its own, it cannot keep this test from noticing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_watcher_ends_with_whoever_would_stop_it() {
    let h = common::build_harness(resident_and_visitor()).await;
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let watcher = persistent_watcher::run_loop(h.state.persistent_watch_deps(), stopped);
    let watcher = tokio::spawn(watcher);
    drop(stop);
    tokio::time::timeout(Duration::from_secs(5), watcher)
        .await
        .expect("the watcher still runs")
        .unwrap();
    h.cleanup().await;
}
