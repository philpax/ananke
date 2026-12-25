//! Integration test: a child that exits on its own leaves nothing of its run
//! behind, and its service's fit verdict goes back to being about the memory
//! that is free.
//!
//! In production a service whose child had died while starting kept the dead
//! pid. The management API took the pid to mean that the model was loaded, so
//! it reported a 22 GiB service as fitting on a card with under 1 GiB free.
#![cfg(feature = "test-fakes")]

mod common;

use std::sync::atomic::Ordering;

use ananke::{
    config::ServiceConfig,
    supervise::{
        EnsureSource, SupervisorHandle, SupervisorSnapshot,
        state::{DisableReason, ServiceState},
    },
};
use ananke_api::{
    internal::fit_verdict::{DeviceShortfall, FitVerdict},
    services::{detail::ServiceDetail, list::ServicesResponse},
    shared::ServiceStateKind,
};
use ananke_config::validate::test_fixtures::minimal_container_config;
use ananke_system::container::FakeContainerState;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{
    TestHarness, build_harness,
    gpu::{GIB, GPU_TOTAL, gpu_service, snapshot_with_used},
    wait_until,
};
use tower::util::ServiceExt;

/// What the service needs of the 24 GiB card.
const SERVICE_GIB: u64 = 22;
/// What the card holds while it is under pressure, from outside or from a
/// workload that ananke lost track of.
const USED: u64 = 23 * GIB;

async fn get(h: &TestHarness, uri: &str) -> Vec<u8> {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = ananke::api::management::router(h.state.clone())
        .oneshot(request)
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "{uri}");
    to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap()
        .to_vec()
}

/// The detail of `demo`, whose verdict and identifiers the list must repeat.
async fn detail(h: &TestHarness) -> ServiceDetail {
    let detail: ServiceDetail =
        serde_json::from_slice(&get(h, "/api/services/demo").await).unwrap();
    let list: ServicesResponse = serde_json::from_slice(&get(h, "/api/services").await).unwrap();
    let row = &list.services[0];
    assert_eq!((row.pid, row.run_id), (detail.pid, detail.run_id));
    assert_eq!(row.fit_verdict.as_ref(), Some(verdict(&detail)));
    detail
}

fn verdict(detail: &ServiceDetail) -> &FitVerdict {
    &detail.placement_preview.as_ref().unwrap().verdict
}

/// The verdict and the memory bar both describe a service that is not loaded,
/// on a card that something else is using.
fn assert_reported_as_not_loaded(detail: &ServiceDetail) {
    assert_eq!(
        verdict(detail),
        &FitVerdict::DoesNotFit {
            shortfalls: vec![DeviceShortfall {
                device: "gpu:0".into(),
                requested_bytes: SERVICE_GIB * GIB,
                available_bytes: GPU_TOTAL - USED,
            }],
        }
    );
    let device = &detail.placement_preview.as_ref().unwrap().devices[0];
    assert_eq!(device.used_by_others_bytes, USED);
}

/// Start `demo` and wait for its child, which stays in `Starting` unless
/// `healthy`.
async fn start(h: &TestHarness, healthy: bool) {
    *h.state.snapshot.write() = snapshot_with_used(0);
    h.echo_state.unhealthy.store(!healthy, Ordering::Relaxed);
    let handle = &h.supervisors[0];
    drop(handle.ensure(EnsureSource::UserRequest).await);
    let state = if healthy {
        ServiceState::Running
    } else {
        ServiceState::Starting
    };
    wait_until("the child", || {
        let peek = handle.peek();
        peek.pid.is_some() && peek.state == state
    })
    .await;
}

fn container_service() -> ServiceConfig {
    let mut svc = gpu_service("demo", SERVICE_GIB);
    svc.container = Some(minimal_container_config("demo:local"));
    svc
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_child_that_exits_leaves_nothing_of_its_run() {
    for healthy in [false, true] {
        let h = build_harness(vec![gpu_service("demo", SERVICE_GIB)]).await;
        let handle = h.supervisors[0].clone();
        start(&h, healthy).await;
        *h.state.snapshot.write() = snapshot_with_used(SERVICE_GIB * GIB);
        let live = detail(&h).await;
        assert_eq!(verdict(&live), &FitVerdict::Fits, "healthy: {healthy}");
        assert_eq!(live.current_allocation.len(), 1);
        assert_eq!(h.state.db.list_running().await.unwrap().len(), 1);

        assert!(h.process_spawner.exit(live.pid.unwrap() as u32, 1));
        *h.state.snapshot.write() = snapshot_with_used(USED);
        for state in [ServiceStateKind::Failed, ServiceStateKind::Idle] {
            wait_until("the exit to be handled", || {
                handle.peek_state().kind() == state
            })
            .await;
            let after = detail(&h).await;
            assert_eq!(after.state, state, "healthy: {healthy}");
            assert_eq!((after.pid, after.run_id), (None, None));
            assert!(after.current_allocation.is_empty());
            assert_reported_as_not_loaded(&after);
            assert!(h.state.db.list_running().await.unwrap().is_empty());
            assert!(h.state.observation.pids(&"demo".into()).is_empty());
        }
        h.cleanup().await;
    }
}

/// The runtime stops answering, so nobody knows whether the container is
/// still running. The service must not claim it, since the supervisor no
/// longer watches it; and must not remove it, nor drop the row that lets the
/// next boot find it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_unconfirmed_exit_keeps_the_record_and_the_workload() {
    for healthy in [false, true] {
        let h = build_harness(vec![container_service()]).await;
        let handle = h.supervisors[0].clone();
        h.container_engine.run_until_stopped();
        start(&h, healthy).await;
        let run_id = handle.peek().run_id.unwrap();
        *h.state.snapshot.write() = snapshot_with_used(USED);
        assert_eq!(verdict(&detail(&h).await), &FitVerdict::Fits);

        h.container_engine.stop_answering_waits();
        wait_until("the service to be idle", || {
            handle.peek_state() == ServiceState::Idle
        })
        .await;

        let after = detail(&h).await;
        assert_eq!((after.pid, after.run_id), (None, None));
        assert!(after.current_allocation.is_empty());
        // The container may still hold its memory, so it counts as in use.
        assert_reported_as_not_loaded(&after);

        let rows = h.state.db.list_running().await.unwrap();
        assert_eq!(rows.len(), 1, "healthy: {healthy}");
        assert_eq!(rows[0].run_id, run_id);
        let container = &h.container_engine.snapshot()[0];
        assert_eq!(rows[0].container_id.as_ref(), Some(&container.id));
        assert_eq!(container.state, FakeContainerState::Running);
        assert_eq!(container.operations, ["create", "start"]);
        h.cleanup().await;
    }
}

/// No supervisor should report a pid outside these states, but one did. The
/// verdict follows the state whatever the pid says.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_leftover_pid_does_not_make_a_service_fit() {
    let h = build_harness(vec![gpu_service("demo", SERVICE_GIB)]).await;
    *h.state.snapshot.write() = snapshot_with_used(USED);
    let report = |state: ServiceState, pid: Option<i32>| {
        let stub = SupervisorHandle::stub_reporting(SupervisorSnapshot {
            name: "demo".into(),
            state,
            run_id: pid.map(i64::from),
            pid,
        });
        h.state.registry.insert("demo".into(), stub.into());
    };

    for state in [
        ServiceState::Idle,
        ServiceState::Stopped,
        ServiceState::Evicted,
        ServiceState::Failed { retry_count: 0 },
        ServiceState::Disabled {
            reason: DisableReason::LaunchFailed,
        },
    ] {
        report(state.clone(), Some(1_866_675));
        let detail = detail(&h).await;
        assert_reported_as_not_loaded(&detail);
        assert_eq!(detail.state, state.kind());
    }

    // The other way round: a start that has its memory but no child yet.
    for state in [
        ServiceState::Starting,
        ServiceState::Running,
        ServiceState::Draining,
    ] {
        report(state, None);
        assert_eq!(verdict(&detail(&h).await), &FitVerdict::Fits);
    }

    h.cleanup().await;
}
