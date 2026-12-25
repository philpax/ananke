//! Integration tests: an operator disable is stored in the database and
//! restored when the service is provisioned again (daemon restart or a
//! reload that adds it), before a persistent service can start; enabling
//! clears it.
#![cfg(feature = "test-fakes")]

mod common;

use std::{
    path::Path,
    sync::{Arc, atomic::Ordering},
    time::Duration,
};

use ananke::{
    api::{management::router, openai},
    config::{Lifecycle, ServiceConfig},
    supervise::{
        DisableResult, EnableResult, EnsureOutcome, EnsureSource, ServiceIdentity,
        SupervisorHandle, SupervisorInit, await_ensure, spawn_supervisor,
        state::{DisableReason, ServiceState},
    },
};
use ananke_db::Database;
use ananke_devices::Allocation;
use ananke_system::FakeProcessState;
use axum::{body::to_bytes, http::StatusCode};
use common::{build_harness, minimal_llama_service, reload, wait_until};
use tower::util::ServiceExt;

async fn post(app: &axum::Router, uri: &str) -> String {
    let req = axum::http::Request::builder()
        .method("POST")
        .uri(uri)
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

async fn disabled_at(h: &common::TestHarness, name: &str) -> Option<i64> {
    h.state.db.service_disabled_at(name).await.unwrap()
}

/// Config text for on-demand services, each with the name it is renamed from.
fn config_toml(services: &[(&str, u16, Option<&str>)]) -> String {
    let mut toml = String::new();
    for (name, port, migrate_from) in services {
        toml += &format!(
            r#"
[[service]]
name = "{name}"
template = "command"
command = ["fake"]
port = {port}
allocation = {{ mode = "static", reserve_gb = 1 }}
devices.placement = "cpu-only"
health.http = ""
"#
        );
        if let Some(old) = migrate_from {
            toml += &format!("migrate_from = \"{old}\"\n");
        }
    }
    toml
}

/// Save `toml` as the config editor does, which reloads it.
async fn save_config(h: &common::TestHarness, toml: String) {
    let (_, hash) = h.state.config.raw();
    h.state.config.apply(toml, hash).await.unwrap();
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn disable_and_enable_write_and_clear_the_stored_mark() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let app = router(h.state.clone());

    assert_eq!(disabled_at(&h, "demo").await, None);
    post(&app, "/api/services/demo/disable").await;
    assert!(disabled_at(&h, "demo").await.is_some());
    // A repeat disable keeps the mark and reports already-disabled.
    let body = post(&app, "/api/services/demo/disable").await;
    assert!(body.contains("already_disabled"), "{body}");
    assert!(disabled_at(&h, "demo").await.is_some());

    post(&app, "/api/services/demo/enable").await;
    assert_eq!(disabled_at(&h, "demo").await, None);

    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn enable_clears_a_stale_mark_on_a_service_that_is_not_disabled() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let app = router(h.state.clone());

    h.state.db.mark_service_disabled("demo", 0).await.unwrap();
    let body = post(&app, "/api/services/demo/enable").await;
    assert!(body.contains("already_enabled"), "{body}");
    assert_eq!(disabled_at(&h, "demo").await, None);

    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn stored_disable_keeps_a_provisioned_persistent_service_from_starting() {
    let h = build_harness(vec![minimal_llama_service("alpha", 0)]).await;
    let alpha = h.state.config.effective().services[0].clone();

    // An earlier run disabled `beta`; this daemon has not provisioned it.
    h.state.db.mark_service_disabled("beta", 0).await.unwrap();

    let mut beta = minimal_llama_service("beta", common::free_port());
    beta.lifecycle = Lifecycle::Persistent;
    beta.private_port = h.echo_port;
    reload(&h, vec![alpha, beta], &["beta"]);
    wait_until("beta provisioned", || {
        h.state.registry.get("beta").is_some()
    })
    .await;
    assert_eq!(
        h.state.registry.get("beta").unwrap().peek_state(),
        ServiceState::Disabled {
            reason: DisableReason::UserDisabled
        }
    );
    // Give a wrongly-sent persistent ensure time to spawn a child.
    tokio::time::sleep(Duration::from_secs(10)).await;
    assert!(
        h.process_spawner.children().is_empty(),
        "a disabled persistent service was started: {:?}",
        h.process_spawner.children()
    );

    let app = router(h.state.clone());
    let body = post(&app, "/api/services/beta/enable").await;
    assert!(body.contains("\"enabled\""), "{body}");
    assert_eq!(disabled_at(&h, "beta").await, None);

    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rename_by_reload_keeps_the_disable() {
    let h = build_harness(vec![]).await;
    let app = router(h.state.clone());
    let port = common::free_port();

    save_config(&h, config_toml(&[("old", port, None)])).await;
    wait_until("old provisioned", || h.state.registry.get("old").is_some()).await;
    post(&app, "/api/services/old/disable").await;
    let id = h.state.db.resolve_service_id("old").await.unwrap();

    save_config(&h, config_toml(&[("new", port, Some("old"))])).await;
    wait_until("new provisioned", || h.state.registry.get("new").is_some()).await;
    assert_eq!(
        h.state.registry.get("new").unwrap().peek_state(),
        ServiceState::Disabled {
            reason: DisableReason::UserDisabled
        }
    );
    // Only the disable is carried: the history stays with the old name.
    assert_ne!(h.state.db.resolve_service_id("new").await.unwrap(), id);
    assert_eq!(h.state.db.resolve_service_id("old").await.unwrap(), id);

    post(&app, "/api/services/new/enable").await;
    assert_eq!(disabled_at(&h, "new").await, None);

    h.cleanup().await;
}

/// Start `name` with a child that ignores SIGTERM, so stopping it takes its
/// whole 10 s `stop_grace`.
async fn start_slow_to_stop(h: &common::TestHarness, name: &str) -> Arc<SupervisorHandle> {
    let handle = h.state.registry.get(name).unwrap();
    h.process_spawner.set_ignore_sigterm(true);
    let started = await_ensure(&handle, Duration::from_secs(5)).await;
    assert!(matches!(started, EnsureOutcome::Ready { .. }));
    handle
}

/// Let the reconciler get as far as waiting for the child to stop.
async fn assert_still_draining(h: &common::TestHarness) {
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(
        h.process_spawner.children()[0].state,
        FakeProcessState::Running
    );
}

async fn assert_new_comes_up_disabled(h: &common::TestHarness) {
    wait_until("new provisioned", || h.state.registry.get("new").is_some()).await;
    assert_eq!(
        h.state.registry.get("new").unwrap().peek_state(),
        ServiceState::Disabled {
            reason: DisableReason::UserDisabled
        }
    );
}

/// The disable is still draining the old service when the rename arrives. The
/// new name has it at once, in case the daemon stops first, but the service
/// waits for the old one.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rename_waits_for_the_old_service_to_stop() {
    let h = build_harness(vec![]).await;
    let port = common::free_port();
    save_config(&h, config_toml(&[("old", port, None)])).await;
    wait_until("old provisioned", || h.state.registry.get("old").is_some()).await;
    let old = start_slow_to_stop(&h, "old").await;
    let id = h.state.db.resolve_service_id("old").await.unwrap();
    let disable = tokio::spawn(async move { old.disable().await });
    while disabled_at(&h, "old").await.is_none() {
        tokio::task::yield_now().await;
    }

    save_config(&h, config_toml(&[("new", port, Some("old"))])).await;
    assert_still_draining(&h).await;
    assert!(h.state.registry.get("new").is_none());
    assert_eq!(h.state.db.resolve_service_id("old").await.unwrap(), id);
    assert!(disabled_at(&h, "new").await.is_some());

    assert_new_comes_up_disabled(&h).await;
    assert_eq!(disable.await.unwrap(), DisableResult::Disabled);
    assert!(h.state.db.list_running().await.unwrap().is_empty());

    h.cleanup().await;
}

/// The second edit turns a pending addition into the new name of a service
/// that the first edit had kept, and whose removal is a later event.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_addition_that_becomes_a_rename_during_a_drain_keeps_the_disable() {
    let h = build_harness(vec![]).await;
    let [slow, old, new] = [(); 3].map(|()| common::free_port());
    save_config(&h, config_toml(&[("old", old, None), ("slow", slow, None)])).await;
    wait_until("both provisioned", || {
        h.state.registry.get("old").is_some() && h.state.registry.get("slow").is_some()
    })
    .await;
    post(&router(h.state.clone()), "/api/services/old/disable").await;
    start_slow_to_stop(&h, "slow").await;

    save_config(&h, config_toml(&[("old", old, None), ("new", new, None)])).await;
    assert_still_draining(&h).await;
    save_config(&h, config_toml(&[("new", old, Some("old"))])).await;

    assert_new_comes_up_disabled(&h).await;
    assert!(h.state.registry.get("old").is_none());

    h.cleanup().await;
}

/// The second rename replaces the first in the config before the first has
/// been applied.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn renaming_again_during_a_drain_keeps_the_disable() {
    let h = build_harness(vec![]).await;
    let port = common::free_port();
    save_config(&h, config_toml(&[("old", port, None)])).await;
    wait_until("old provisioned", || h.state.registry.get("old").is_some()).await;
    let old = start_slow_to_stop(&h, "old").await;
    let disable = tokio::spawn(async move { old.disable().await });

    save_config(&h, config_toml(&[("mid", port, Some("old"))])).await;
    assert_still_draining(&h).await;
    save_config(&h, config_toml(&[("new", port, Some("mid"))])).await;

    assert_new_comes_up_disabled(&h).await;
    assert_eq!(disable.await.unwrap(), DisableResult::Disabled);

    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn disabling_a_running_service_stores_the_mark() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(r#"{"model":"demo","messages":[]}"#))
        .unwrap();
    let resp = openai::router(h.state.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(h.supervisors[0].peek_state(), ServiceState::Running);

    let body = post(&router(h.state.clone()), "/api/services/demo/disable").await;
    assert!(body.contains("\"disabled\""), "{body}");
    assert!(disabled_at(&h, "demo").await.is_some());
    assert_eq!(
        h.supervisors[0].peek_state(),
        ServiceState::Disabled {
            reason: DisableReason::UserDisabled
        }
    );

    h.cleanup().await;
}

/// The mark is written before the start is aborted, so a daemon that dies while
/// the child is still being killed has it on the next boot.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn disabling_a_starting_service_stores_the_mark_before_the_child_is_dead() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let handle = h.supervisors[0].clone();
    h.process_spawner.set_ignore_sigterm(true);
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    drop(handle.ensure(EnsureSource::UserRequest).await);
    wait_until("the child to spawn", || handle.peek().pid.is_some()).await;

    let disable = tokio::spawn({
        let handle = handle.clone();
        async move { handle.disable().await }
    });
    // Into the 5 s SIGTERM grace.
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(
        h.process_spawner.children()[0].state,
        FakeProcessState::Running
    );
    assert!(disabled_at(&h, "demo").await.is_some());

    assert_eq!(disable.await.unwrap(), DisableResult::Disabled);
    assert_eq!(
        handle.peek_state(),
        ServiceState::Disabled {
            reason: DisableReason::UserDisabled
        }
    );

    h.cleanup().await;
}

/// A service that its first failed start disables.
fn disabled_by_one_failure(name: &str) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.auto_restart.max_restarts = 1;
    svc
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_health_timeout_is_not_stored() {
    let h = build_harness(vec![disabled_by_one_failure("demo")]).await;
    let handle = h.supervisors[0].clone();
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    drop(handle.ensure(EnsureSource::UserRequest).await);

    wait_until("the health check to time out", || {
        handle.peek_state()
            == ServiceState::Disabled {
                reason: DisableReason::HealthTimeout,
            }
    })
    .await;
    assert_eq!(disabled_at(&h, "demo").await, None);

    h.cleanup().await;
}

/// Writes fail while a second connection has the table under another name.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_disable_that_cannot_be_stored_changes_nothing() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("refused_disable.sqlite");
    _ = std::fs::remove_file(&path);
    let mut h = build_harness(vec![disabled_by_one_failure("demo")]).await;
    h.state.db = Database::open(&path).await.unwrap();
    let sql = rusqlite::Connection::open(&path).unwrap();
    let break_writes = "ALTER TABLE disabled_services RENAME TO away";
    let mend_writes = "ALTER TABLE away RENAME TO disabled_services";
    sql.execute_batch(break_writes).unwrap();

    let svc = h.state.config.effective().services[0].clone();
    let init = SupervisorInit {
        identity: ServiceIdentity::from_service(&svc),
        allocation: Allocation::from_override(&svc.placement_override),
        service_id: h.state.db.upsert_service("demo", 0).await.unwrap(),
        last_activity: h.state.activity.get_or_init(&svc.name),
        inflight: h.state.inflight.counter(&svc.name),
        disabled: false,
    };
    let handle = spawn_supervisor(init, svc, h.state.supervisor_deps());
    let assert_refused_in = async |state: ServiceState| {
        assert_eq!(handle.peek_state(), state);
        let result = handle.disable().await;
        assert!(
            matches!(result, DisableResult::PersistFailed(_)),
            "{state:?}: {result:?}"
        );
        assert_eq!(handle.peek_state(), state);
    };

    assert_refused_in(ServiceState::Idle).await;

    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    drop(handle.ensure(EnsureSource::UserRequest).await);
    wait_until("the child to spawn", || handle.peek().pid.is_some()).await;
    assert_refused_in(ServiceState::Starting).await;

    let timed_out = ServiceState::Disabled {
        reason: DisableReason::HealthTimeout,
    };
    wait_until("the health check to time out", || {
        handle.peek_state() == timed_out
    })
    .await;
    assert_refused_in(timed_out.clone()).await;
    assert!(matches!(
        handle.enable().await,
        EnableResult::PersistFailed(_)
    ));
    assert_eq!(handle.peek_state(), timed_out);

    sql.execute_batch(mend_writes).unwrap();
    assert_eq!(handle.enable().await, EnableResult::Enabled);
    sql.execute_batch(break_writes).unwrap();
    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    drop(handle.ensure(EnsureSource::UserRequest).await);
    wait_until("the service to run", || {
        handle.peek_state() == ServiceState::Running
    })
    .await;
    assert_refused_in(ServiceState::Running).await;

    let pid = handle.peek().pid.unwrap();
    h.process_spawner.exit(pid as u32, 1);
    let failed = ServiceState::Failed { retry_count: 0 };
    wait_until("the exit to be seen", || handle.peek_state() == failed).await;
    assert_refused_in(failed).await;

    handle.shutdown().await;
    h.cleanup().await;
}

/// Once the supervisor task is gone nothing can be stored, so enable and
/// disable must not report success.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_stopped_supervisor_does_not_report_success() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let handle = h.supervisors[0].clone();
    handle.shutdown().await;
    assert!(matches!(
        handle.disable().await,
        DisableResult::PersistFailed(_)
    ));
    assert!(matches!(
        handle.enable().await,
        EnableResult::PersistFailed(_)
    ));
    assert_eq!(disabled_at(&h, "demo").await, None);

    h.cleanup().await;
}
