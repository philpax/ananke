//! Integration test: how long services stay loaded, and when persistent ones
//! come back.
#![cfg(feature = "test-fakes")]

mod common;

use std::time::Duration;

use ananke::{
    config::{DeviceSlot, ServiceConfig},
    supervise::{EnsureOutcome, SupervisorHandle, await_ensure, state::ServiceState},
};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot};
use common::{TestHarness, build_harness_with_snapshot, minimal_llama_service, wait_until};
use tokio::time::sleep;

const MINUTE: Duration = Duration::from_secs(60);
const HOUR: Duration = Duration::from_secs(3600);

/// A service that takes most of the memory `harness` has.
fn service(name: &str) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_override = [(DeviceSlot::Cpu, 10 * 1024)].into();
    svc
}

/// A daemon with room for one `service` at a time.
async fn harness(services: Vec<ServiceConfig>) -> TestHarness {
    let snapshot = DeviceSnapshot {
        gpus: Vec::new(),
        cpu: Some(CpuSnapshot {
            total_bytes: 15 << 30,
            available_bytes: 15 << 30,
        }),
        taken_at_ms: 0,
    };
    build_harness_with_snapshot(services, snapshot).await
}

/// Start the service as a client's request or an operator would.
async fn request(handle: &SupervisorHandle) {
    let outcome = await_ensure(handle, 10 * MINUTE).await;
    assert!(matches!(outcome, EnsureOutcome::Ready { .. }));
    assert_eq!(handle.peek_state(), ServiceState::Running);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_never_times_out_stays_until_its_memory_is_needed() {
    let mut kept = service("kept");
    kept.idle_timeout_ms = None;
    // It yields even to a service that matters less.
    kept.priority = 60;
    let h = harness(vec![kept, service("other")]).await;
    let [kept, other] = [0, 1].map(|i| h.supervisors[i].clone());

    request(&kept).await;
    sleep(24 * HOUR).await;
    assert_eq!(kept.peek_state(), ServiceState::Running);
    assert_eq!(h.process_spawner.children().len(), 1, "it never restarted");

    request(&other).await;
    wait_until("the eviction", || !kept.peek_state().is_active()).await;
    h.cleanup().await;
}
