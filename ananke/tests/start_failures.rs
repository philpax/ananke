//! Integration test: a service that fails to start may try again, until it
//! has failed three times within 30 minutes; and each failure says why, in
//! the service detail, the run's log, and the event stream.
//!
//! Before this, one health timeout disabled a service until an operator
//! stepped in, a child that kept dying was started forever, and in both cases
//! the reason was only in the daemon's own log.
#![cfg(feature = "test-fakes")]

mod common;

use std::{path::PathBuf, sync::atomic::Ordering, time::Duration};

use ananke::{
    config::{Lifecycle, ServiceConfig},
    supervise::{
        EnsureFailure, EnsureOutcome, EnsureSource, PersistentWatchDeps, SupervisorHandle,
        await_ensure,
        drain::DrainReason,
        persistent_watcher,
        state::{DisableReason, ServiceState},
    },
};
use ananke_api::{
    events::Event,
    internal::log_line::LogLine,
    metrics::FailuresResponse,
    services::detail::ServiceDetail,
    shared::{
        FailureKind,
        errors::{ApiError, ApiErrorCodeSlug},
    },
};
use ananke_config::validate::test_fixtures::minimal_container_config;
use ananke_db::models::ServiceFailure;
use axum::{
    body::{Body, Bytes, to_bytes},
    http::{Request, StatusCode},
};
use common::{TestHarness, build_harness, gpu, minimal_llama_service, set_model_path, wait_until};
use serde::de::DeserializeOwned;
use tokio::time::{Instant, sleep};
use tower::util::ServiceExt;

const MINUTE: Duration = Duration::from_secs(60);
/// The health timeout, and the grace in which a child may still become healthy
/// or exit on its own.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(5);
const HEALTH_GRACE: Duration = Duration::from_secs(10);

const BY_TIMEOUT: ServiceState = ServiceState::Disabled {
    reason: DisableReason::HealthTimeout,
};
const BY_LAUNCH: ServiceState = ServiceState::Disabled {
    reason: DisableReason::LaunchFailed,
};

async fn harness(svc: ServiceConfig) -> TestHarness {
    let h = build_harness(vec![svc]).await;
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    h
}

async fn detail(h: &TestHarness) -> ServiceDetail {
    get(h, "/api/services/demo").await
}

async fn get<T: DeserializeOwned>(h: &TestHarness, uri: &str) -> T {
    serde_json::from_slice(&send(h, uri).await.1).unwrap()
}

async fn send(h: &TestHarness, uri: &str) -> (StatusCode, Bytes) {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = ananke::api::management::router(h.state.clone())
        .oneshot(request)
        .await
        .unwrap();
    let status = response.status();
    (
        status,
        to_bytes(response.into_body(), 1024 * 1024).await.unwrap(),
    )
}

/// The `(kind, message)` of why the service is down.
async fn last_error(h: &TestHarness) -> Option<(FailureKind, String)> {
    detail(h).await.last_error.map(|e| (e.kind, e.message))
}

/// Ask for the service as a request would, and wait for the answer.
async fn request(handle: &SupervisorHandle) -> Result<(), EnsureFailure> {
    match await_ensure(handle, 10 * MINUTE).await {
        EnsureOutcome::Ready { .. } => Ok(()),
        EnsureOutcome::Failed(failure) => Err(failure),
    }
}

/// Start the service and wait for its child, whose pid this returns.
async fn start(handle: &SupervisorHandle) -> u32 {
    drop(handle.ensure(EnsureSource::UserRequest).await);
    wait_until("the child", || handle.peek().pid.is_some()).await;
    handle.peek().pid.unwrap() as u32
}

/// Start the service, end its child with `end`, and wait for the state that
/// follows, once any backoff is over.
async fn start_and(h: &TestHarness, end: impl Fn(u32) -> bool) -> ServiceState {
    let handle = &h.supervisors[0];
    let pid = start(handle).await;
    assert!(end(pid));
    wait_until("the failure to be handled", || {
        matches!(
            handle.peek_state(),
            ServiceState::Idle | ServiceState::Disabled { .. }
        )
    })
    .await;
    handle.peek_state()
}

async fn log(h: &TestHarness) -> Vec<LogLine> {
    let id = h
        .state
        .db
        .resolve_service_id("demo")
        .await
        .unwrap()
        .unwrap();
    let mut lines: Vec<_> = h
        .state
        .db
        .fetch_service_logs(id)
        .await
        .unwrap()
        .into_iter()
        .map(|row| row.into_line())
        .collect();
    lines.sort_by_key(LogLine::position);
    lines
}

fn start_failures(rx: &mut tokio::sync::broadcast::Receiver<Event>) -> Vec<FailureKind> {
    std::iter::from_fn(|| rx.try_recv().ok())
        .filter_map(|event| match event {
            Event::StartFailed { kind, .. } => Some(kind),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_third_health_timeout_in_half_an_hour_disables() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    let mut events = h.state.events.subscribe();

    for expected in [ServiceState::Idle, ServiceState::Idle, BY_TIMEOUT] {
        assert!(matches!(
            request(&handle).await,
            Err(EnsureFailure::StartFailed(_))
        ));
        assert_eq!(handle.peek_state(), expected);
    }
    let told: Vec<_> = std::iter::from_fn(|| events.try_recv().ok())
        .filter_map(|event| match event {
            Event::StartFailed { kind, message, .. } => Some((kind, message)),
            _ => None,
        })
        .collect();
    let cause = "the health check on /health did not pass within 5s";
    let consequence = "disabled after 3 failed starts within 30m";
    let timed_out = |message: &str| (FailureKind::HealthTimeout, message.to_string());
    let last = format!("{cause}; {consequence}");
    assert_eq!(told, [timed_out(cause), timed_out(cause), timed_out(&last)]);
    let verdict = log(&h).await.pop().unwrap().line;
    assert_eq!(verdict, format!("health_timeout: {last}"));

    // The detail keeps what happened apart from what the daemon did about it.
    let after = detail(&h).await;
    assert_eq!(after.recent_failures.len(), 3);
    assert_eq!(after.last_error.as_ref(), Some(&after.recent_failures[0]));
    assert_eq!(last_error(&h).await, Some(timed_out(cause)));
    let consequences = after
        .recent_failures
        .iter()
        .map(|f| f.consequence.as_deref());
    assert!(consequences.eq([Some(consequence), None, None]));
    assert!(matches!(
        request(&handle).await,
        Err(EnsureFailure::ServiceDisabled(_))
    ));

    // Enabling grants a new budget, but does not explain the failure away. The
    // service is not disabled any more, so nothing says that it is.
    handle.enable().await;
    let enabled = detail(&h).await;
    assert_eq!(last_error(&h).await, Some(timed_out(cause)));
    assert_eq!(enabled.last_error.unwrap().consequence, None);
    assert_eq!(enabled.recent_failures[0].consequence, None);
    for _ in 0..2 {
        assert!(request(&handle).await.is_err());
        assert_eq!(handle.peek_state(), ServiceState::Idle);
    }

    // Only a start that works does.
    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    request(&handle).await.unwrap();
    let running = detail(&h).await;
    assert_eq!(running.last_error, None);
    assert_eq!(running.recent_failures.len(), 5);
    h.cleanup().await;
}

/// An operator can disable a service on top of what the daemon did, and it is
/// the operator who keeps it down from then on.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_operators_disable_replaces_the_daemons() {
    let mut svc = minimal_llama_service("demo", 0);
    svc.auto_restart.max_restarts = 1;
    let h = harness(svc).await;
    let handle = h.supervisors[0].clone();
    assert!(request(&handle).await.is_err());
    assert_eq!(handle.peek_state(), BY_TIMEOUT);
    let error = detail(&h).await.last_error.unwrap();
    assert_eq!(
        error.consequence.as_deref(),
        Some("disabled after 1 failed start within 30m")
    );

    handle.disable().await;
    let after = detail(&h).await;
    assert_eq!(after.disabled_reason, Some(DisableReason::UserDisabled));
    let error = after.last_error.unwrap();
    assert_eq!(error.kind, FailureKind::HealthTimeout);
    assert_eq!(error.consequence, None);
    h.cleanup().await;
}

/// A service with steady traffic gets commands all through its backoff. They
/// used to start the wait over, so a client that retried more often than the
/// wait is long kept its own service down.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn steady_requests_do_not_put_off_the_next_start() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    let pid = start(&handle).await;
    assert!(h.process_spawner.exit(pid, 1));
    wait_until("the backoff", || {
        handle.peek_state() == ServiceState::Failed { retry_count: 0 }
    })
    .await;

    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    let failed = Instant::now();
    while request(&handle).await.is_err() {
        assert!(failed.elapsed() < Duration::from_secs(10), "still waiting");
        handle.ping();
        handle.enable().await;
        sleep(Duration::from_millis(700)).await;
    }
    assert!(failed.elapsed() >= Duration::from_millis(1900));
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn failures_that_are_far_apart_never_disable() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    for _ in 0..5 {
        assert!(request(&handle).await.is_err());
        assert_eq!(handle.peek_state(), ServiceState::Idle);
        sleep(15 * MINUTE).await;
    }
    h.cleanup().await;
}

/// The limits are those of the auto-restart cap, read when a start fails.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_auto_restart_limits_apply() {
    let mut svc = minimal_llama_service("demo", 0);
    svc.auto_restart.max_restarts = 2;
    svc.auto_restart.flap_window_ms = 60_000;
    let h = harness(svc).await;
    let handle = h.supervisors[0].clone();

    assert!(request(&handle).await.is_err());
    sleep(MINUTE).await;
    assert!(request(&handle).await.is_err());
    assert_eq!(handle.peek_state(), ServiceState::Idle);
    assert!(request(&handle).await.is_err());
    assert_eq!(handle.peek_state(), BY_TIMEOUT);
    h.cleanup().await;
}

/// The child's last words arrive after its exit status. The verdict still
/// follows them in the log, and repeats the last one.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_child_that_dies_while_starting_says_why() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    h.process_spawner
        .set_last_words("loading model\ncudaMalloc failed: out of memory\n\n");
    let mut events = h.state.events.subscribe();

    assert_eq!(
        start_and(&h, |pid| h.process_spawner.exit(pid, 134)).await,
        ServiceState::Idle
    );
    let error = detail(&h).await.last_error.unwrap();
    assert_eq!(error.kind, FailureKind::ExitedEarly);
    assert_eq!(
        error.message,
        "the process exited with code 134 before its health check passed; \
         its last output was: cudaMalloc failed: out of memory"
    );
    assert_eq!(start_failures(&mut events), [FailureKind::ExitedEarly]);

    let log = log(&h).await;
    let lines: Vec<_> = log
        .iter()
        .map(|l| (l.stream.as_str(), l.line.as_str()))
        .collect();
    let verdict = format!("exited_early: {}", error.message);
    assert_eq!(
        lines,
        [
            ("stderr", "loading model"),
            ("stderr", "cudaMalloc failed: out of memory"),
            ("stderr", ""),
            ("daemon", verdict.as_str()),
        ]
    );
    assert!(log.iter().all(|l| Some(l.run_id) == error.run_id));

    for expected in [ServiceState::Idle, BY_LAUNCH] {
        assert_eq!(
            start_and(&h, |pid| h.process_spawner.exit(pid, 134)).await,
            expected
        );
    }
    h.cleanup().await;
}

/// In the incident the child gave up seconds after its deadline, stuck in a
/// driver, and the daemon had already settled for "timed out".
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_child_that_dies_just_after_the_deadline_says_why() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    let pid = start(&handle).await;
    sleep(HEALTH_TIMEOUT + HEALTH_GRACE / 2).await;
    assert_eq!(handle.peek_state(), ServiceState::Starting);

    assert!(h.process_spawner.exit(pid, 134));
    wait_until("the exit to be handled", || handle.peek().pid.is_none()).await;
    let (kind, message) = last_error(&h).await.unwrap();
    assert_eq!(kind, FailureKind::ExitedEarly);
    assert_eq!(
        message,
        "the process exited with code 134 just after its health check timed out"
    );
    h.cleanup().await;
}

/// The grace is no use to a child that is about to be ready unless someone
/// still asks it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_child_that_is_healthy_just_after_the_deadline_is_kept() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    let waiting = tokio::spawn({
        let handle = handle.clone();
        async move { request(&handle).await }
    });
    wait_until("the child", || handle.peek().pid.is_some()).await;
    sleep(HEALTH_TIMEOUT + HEALTH_GRACE / 2).await;
    assert_eq!(handle.peek_state(), ServiceState::Starting);

    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    waiting.await.unwrap().unwrap();
    assert_eq!(handle.peek_state(), ServiceState::Running);
    assert!(detail(&h).await.recent_failures.is_empty());
    assert_eq!(h.process_spawner.children().len(), 1);
    h.cleanup().await;
}

/// The grace does not hold up anyone who wants the memory.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_past_its_deadline_can_still_be_stopped() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    start(&handle).await;
    sleep(HEALTH_TIMEOUT + HEALTH_GRACE / 2).await;
    let asked = Instant::now();
    handle.begin_drain(DrainReason::UserKilled).await;
    assert!(asked.elapsed() < Duration::from_secs(1));
    assert_eq!(handle.peek_state(), ServiceState::Idle);
    assert_eq!(last_error(&h).await, None);
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn oom_kills_count_like_any_other_failure() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let before = h.state.rolling.get(&"demo".into()).vram.mean;
    let by_oom = ServiceState::Disabled {
        reason: DisableReason::Oom,
    };
    for expected in [ServiceState::Idle, ServiceState::Idle, by_oom] {
        let state = start_and(&h, |pid| {
            h.process_spawner.kill_from_outside(pid, libc::SIGKILL)
        })
        .await;
        assert_eq!(state, expected);
        assert_eq!(last_error(&h).await.unwrap().0, FailureKind::Oom);
    }
    assert!(h.state.rolling.get(&"demo".into()).vram.mean > before);
    h.cleanup().await;
}

/// Stopping, evicting, or disabling a service while it starts is not a
/// failure, however often it happens.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_aborted_start_is_not_a_failure() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let handle = h.supervisors[0].clone();
    for reason in [DrainReason::UserKilled, DrainReason::Eviction] {
        for _ in 0..3 {
            start(&handle).await;
            handle.begin_drain(reason).await;
            assert_eq!(handle.peek_state(), ServiceState::Idle);
        }
    }
    start(&handle).await;
    handle.disable().await;
    handle.enable().await;
    assert!(detail(&h).await.recent_failures.is_empty());
    h.cleanup().await;
}

/// Requests that arrive together find out together. Each used to plan a start
/// of its own, so three of them were enough to disable the service.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn requests_at_the_same_time_are_one_failure() {
    let h = harness(unplannable()).await;
    let handle = h.supervisors[0].clone();
    let answers = futures::future::join_all((0..5).map(|_| request(&handle))).await;
    assert!(
        answers
            .iter()
            .all(|a| matches!(a, Err(EnsureFailure::StartFailed(_)))),
        "{answers:?}"
    );
    assert_eq!(handle.peek_state(), ServiceState::Failed { retry_count: 0 });
    assert_eq!(detail(&h).await.recent_failures.len(), 1);
    h.cleanup().await;
}

/// A service whose model file does not exist, so that no start can be planned.
fn unplannable() -> ServiceConfig {
    let mut svc = minimal_llama_service("demo", 0);
    svc.placement_override.clear();
    set_model_path(&mut svc, &PathBuf::from("/models/missing.gguf"));
    svc
}

/// Nothing is launched for these, so there is no run to log to unless one is
/// made up.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_never_gets_a_process_says_why() {
    let h = harness(unplannable()).await;
    let handle = h.supervisors[0].clone();
    for expected in [
        ServiceState::Failed { retry_count: 0 },
        ServiceState::Failed { retry_count: 1 },
        BY_LAUNCH,
    ] {
        assert!(matches!(
            request(&handle).await,
            Err(EnsureFailure::StartFailed(m)) if m.contains("estimator")
        ));
        assert_eq!(handle.peek_state(), expected);
        assert_eq!(last_error(&h).await.unwrap().0, FailureKind::PlanFailed);
        wait_until("the backoff to end", || {
            !matches!(handle.peek_state(), ServiceState::Failed { .. })
        })
        .await;
    }
    let lines = log(&h).await;
    assert_eq!(lines.len(), 3);
    assert!(
        lines
            .iter()
            .all(|l| l.stream == "daemon" && l.line.starts_with("plan_failed: "))
    );
    assert!(lines.is_sorted_by(|a, b| a.run_id < b.run_id));
    h.cleanup().await;

    // The container cannot be created.
    let mut no_image = gpu::gpu_service("demo", 1);
    no_image.container = Some(minimal_container_config("missing:local"));
    let h = harness(no_image).await;
    *h.state.snapshot.write() = gpu::snapshot_with_used(0);
    h.container_engine.fail_create("no such image");
    assert!(request(&h.supervisors[0]).await.is_err());
    assert_eq!(
        h.supervisors[0].peek_state(),
        ServiceState::Failed { retry_count: 0 }
    );
    let (kind, message) = last_error(&h).await.unwrap();
    assert_eq!(kind, FailureKind::LaunchFailed);
    assert!(message.contains("no such image"), "{message}");
    h.cleanup().await;
}

/// When the container runtime stops answering, nobody knows whether the
/// workload ended, so it is not held against the service.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_exit_that_nobody_confirmed_is_not_counted() {
    for healthy in [false, true] {
        let mut svc = gpu::gpu_service("demo", 1);
        svc.container = Some(minimal_container_config("demo:local"));
        let h = harness(svc).await;
        *h.state.snapshot.write() = gpu::snapshot_with_used(0);
        h.echo_state.unhealthy.store(!healthy, Ordering::Relaxed);
        let handle = h.supervisors[0].clone();
        let mut events = h.state.events.subscribe();
        for _ in 0..4 {
            h.container_engine.run_until_stopped();
            start(&handle).await;
            if healthy {
                wait_until("the service", || {
                    handle.peek_state() == ServiceState::Running
                })
                .await;
            }
            h.container_engine.stop_answering_waits();
            wait_until("the loss to be handled", || {
                handle.peek_state() == ServiceState::Idle
            })
            .await;
            let (kind, message) = last_error(&h).await.unwrap();
            assert_eq!(kind, FailureKind::ExitUnconfirmed);
            assert!(
                message.starts_with("lost track of the process"),
                "{message}"
            );
        }
        assert!(start_failures(&mut events).is_empty());
        h.cleanup().await;
    }
}

/// Not counting it must not mean trying again at once, each time leaving
/// another container behind that may still be running.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_background_waits_after_an_unconfirmed_exit_too() {
    let mut svc = gpu::gpu_service("demo", 1);
    svc.container = Some(minimal_container_config("demo:local"));
    svc.lifecycle = Lifecycle::Persistent;
    let h = harness(svc).await;
    *h.state.snapshot.write() = gpu::snapshot_with_used(0);
    h.container_engine.stop_answering_waits();
    let (_stop, stopped) = tokio::sync::watch::channel(false);
    let watcher = tokio::spawn(persistent_watcher::run_loop(watch_deps(&h), stopped));
    sleep(5 * MINUTE).await;
    let starts = h.container_engine.snapshot().len();
    assert!((5..=10).contains(&starts), "{starts} starts in 5 minutes");
    watcher.abort();
    h.cleanup().await;
}

/// Enabling a service is a fresh start for the watcher as well.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_background_does_not_wait_after_an_enable() {
    let mut svc = minimal_llama_service("demo", 0);
    svc.lifecycle = Lifecycle::Persistent;
    svc.auto_restart.max_restarts = 1;
    let h = harness(svc).await;
    let handle = h.supervisors[0].clone();
    let pid = start(&handle).await;
    assert!(h.process_spawner.exit(pid, 1));
    wait_until("the failure", || handle.peek_state() == BY_LAUNCH).await;

    let (_stop, stopped) = tokio::sync::watch::channel(false);
    let watcher = tokio::spawn(persistent_watcher::run_loop(watch_deps(&h), stopped));
    handle.enable().await;
    let enabled = Instant::now();
    wait_until("the next attempt", || handle.peek().pid.is_some()).await;
    assert!(enabled.elapsed() < Duration::from_secs(10));
    watcher.abort();
    h.cleanup().await;
}

/// The wait is for a service that cannot start. One that has been healthy since
/// is only waiting for its memory.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_background_does_not_wait_after_a_healthy_start() {
    let mut svc = minimal_llama_service("demo", 0);
    svc.lifecycle = Lifecycle::Persistent;
    let h = harness(svc).await;
    let handle = h.supervisors[0].clone();
    for _ in 0..2 {
        assert!(request(&handle).await.is_err());
    }
    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    request(&handle).await.unwrap();
    handle.begin_drain(DrainReason::Eviction).await;

    let (_stop, stopped) = tokio::sync::watch::channel(false);
    let watcher = tokio::spawn(persistent_watcher::run_loop(watch_deps(&h), stopped));
    let evicted = Instant::now();
    wait_until("the next start", || handle.peek().pid.is_some()).await;
    assert!(evicted.elapsed() < Duration::from_secs(10));

    // It has not made up for the starts that failed, though.
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    handle.begin_drain(DrainReason::Eviction).await;
    assert!(request(&handle).await.is_err());
    assert_eq!(handle.peek_state(), BY_TIMEOUT);
    watcher.abort();
    h.cleanup().await;
}

fn watch_deps(h: &TestHarness) -> PersistentWatchDeps {
    PersistentWatchDeps {
        config: h.state.config.clone(),
        registry: h.state.registry.clone(),
        events: h.state.events.clone(),
    }
}

/// A crash is reported like a failed start, but it does not use up the starts.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_crash_while_running_is_reported_but_not_counted() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let mut events = h.state.events.subscribe();
    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    let handle = h.supervisors[0].clone();
    for _ in 0..4 {
        request(&handle).await.unwrap();
        assert_eq!(last_error(&h).await, None);
        assert_eq!(
            start_and(&h, |pid| h.process_spawner.exit(pid, 1)).await,
            ServiceState::Idle
        );
        assert_eq!(
            last_error(&h).await.unwrap(),
            (
                FailureKind::Crashed,
                "the process exited with code 1 while it was running".into()
            )
        );
    }
    assert!(start_failures(&mut events).is_empty());
    h.cleanup().await;
}

/// Ctrl-C, and systemd by default, signal the children together with the
/// daemon. They are gone before the daemon asks them to stop, which is neither
/// a crash nor a start that failed.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_child_that_goes_down_with_the_daemon_did_not_fail() {
    for (healthy, end) in [(false, libc::SIGINT), (true, libc::SIGTERM), (true, 0)] {
        let h = harness(minimal_llama_service("demo", 0)).await;
        h.echo_state.unhealthy.store(!healthy, Ordering::Relaxed);
        let handle = h.supervisors[0].clone();
        let pid = start(&handle).await;
        if healthy {
            wait_until("the service", || {
                handle.peek_state() == ServiceState::Running
            })
            .await;
        }
        // A child that handles the signal exits by itself, and later. One that
        // does not can be gone before the daemon has looked at its own.
        if end == 0 {
            h.shutting_down.send(true).unwrap();
            assert!(h.process_spawner.exit(pid, 0));
        } else {
            assert!(h.process_spawner.kill_from_outside(pid, end));
            sleep(Duration::from_millis(50)).await;
            h.shutting_down.send(true).unwrap();
        }
        wait_until("the supervisor to stop", || {
            handle.peek_state() == ServiceState::Stopped
        })
        .await;
        let after = detail(&h).await;
        assert_eq!(after.last_error, None, "healthy: {healthy}");
        assert!(after.recent_failures.is_empty());
        assert!(log(&h).await.is_empty());
        assert!(h.state.db.list_running().await.unwrap().is_empty());
        // The daemon still asks it to stop, and must not wait for an answer.
        handle.shutdown().await;
        h.cleanup().await;
    }
}

/// Anyone else who stops the process is reported.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_signal_without_a_shutdown_is_a_failure() {
    let h = harness(minimal_llama_service("demo", 0)).await;
    let state = start_and(&h, |pid| {
        h.process_spawner.kill_from_outside(pid, libc::SIGTERM)
    })
    .await;
    assert_eq!(state, ServiceState::Idle);
    assert_eq!(
        last_error(&h).await.unwrap(),
        (
            FailureKind::ExitedEarly,
            "the process was killed by SIGTERM before its health check passed".into()
        )
    );
    h.cleanup().await;
}

/// The watcher asks every five seconds. Its attempts are spread out, so that a
/// problem that passes within minutes does not leave the service disabled, and
/// they end once the service is.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_persistent_service_spaces_out_its_retries() {
    let mut svc = minimal_llama_service("demo", 0);
    svc.lifecycle = Lifecycle::Persistent;
    let h = harness(svc).await;
    let handle = h.supervisors[0].clone();
    let (stop, stopped) = tokio::sync::watch::channel(false);
    let watcher = tokio::spawn(persistent_watcher::run_loop(watch_deps(&h), stopped));

    let mut failed_at = Vec::new();
    let mut started_at = Vec::new();
    for _ in 0..3 {
        wait_until_long("the next attempt", || handle.peek().pid.is_some()).await;
        started_at.push(Instant::now());
        assert!(h.process_spawner.exit(handle.peek().pid.unwrap() as u32, 1));
        wait_until("the exit", || handle.peek().pid.is_none()).await;
        failed_at.push(Instant::now());
    }
    let waits: Vec<_> = (1..3)
        .map(|i| (started_at[i] - failed_at[i - 1]).as_secs())
        .collect();
    assert!((30..40).contains(&waits[0]), "{waits:?}");
    assert!((300..310).contains(&waits[1]), "{waits:?}");
    wait_until("the third failure", || handle.peek_state() == BY_LAUNCH).await;
    sleep(60 * MINUTE).await;
    assert_eq!(h.process_spawner.children().len(), 3);

    // A request does not wait for the watcher's next attempt.
    handle.enable().await;
    wait_until_long("the next attempt", || handle.peek().pid.is_some()).await;
    h.process_spawner.exit(handle.peek().pid.unwrap() as u32, 1);
    wait_until("the backoff to end", || {
        handle.peek_state() == ServiceState::Idle
    })
    .await;
    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    let asked = Instant::now();
    request(&handle).await.unwrap();
    assert!(asked.elapsed() < Duration::from_secs(5));

    stop.send(true).unwrap();
    watcher.await.unwrap();
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn failures_can_be_listed_across_services() {
    let h = build_harness(vec![
        minimal_llama_service("demo", 0),
        minimal_llama_service("other", 0),
    ])
    .await;
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    assert!(request(&h.supervisors[0]).await.is_err());
    let failed = detail(&h).await.last_error.unwrap();
    let crash = ServiceFailure {
        service_id: h
            .state
            .db
            .resolve_service_id("other")
            .await
            .unwrap()
            .unwrap(),
        run_id: None,
        at_ms: failed.at_ms - 1,
        kind: FailureKind::Crashed,
        message: "the process exited".into(),
        consequence: Some("disabled".into()),
    };
    h.state.db.insert_service_failure(&crash).await.unwrap();

    let listed = async |query: String| {
        let body: FailuresResponse = get(&h, &format!("/api/failures{query}")).await;
        body.failures
            .into_iter()
            .map(|f| (f.service, f.kind, f.message))
            .collect::<Vec<_>>()
    };
    let demo = (
        "demo".to_string(),
        FailureKind::HealthTimeout,
        failed.message.clone(),
    );
    let other = ("other".to_string(), FailureKind::Crashed, crash.verdict());
    assert_eq!(listed(String::new()).await, [other.clone(), demo.clone()]);
    assert_eq!(listed("?service=other".into()).await, [other]);
    assert_eq!(listed(format!("?since={}", failed.at_ms)).await, [demo]);
    assert_eq!(listed("?service=unknown".into()).await, []);

    // Not being able to look is not the same as finding nothing.
    h.state.db.break_services_for_test();
    let (status, body) = send(&h, "/api/failures?service=demo").await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let error: ApiError = serde_json::from_slice(&body).unwrap();
    assert_eq!(error.error.code, ApiErrorCodeSlug::QueryFailed);
    h.cleanup().await;
}

/// As [`wait_until`], for something that takes minutes.
async fn wait_until_long(what: &str, mut cond: impl FnMut() -> bool) {
    tokio::time::timeout(20 * MINUTE, async {
        while !cond() {
            sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}
