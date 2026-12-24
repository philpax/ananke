//! Integration test: the management API holds a blocked service at
//! `does_not_fit` for 30 seconds after its peer was last busy, and lets go
//! early only when the service fits or leaves the config.
//!
//! `a` is loaded and `b` wants the same card, so `b` computes as `does_not_fit`
//! while `a` has a request in flight and as `needs_eviction` otherwise. All
//! waits are on paused time.
#![cfg(feature = "test-fakes")]

mod common;

use std::time::Duration;

use ananke::config::{EffectiveConfig, ServiceConfig};
use ananke_api::{
    internal::fit_verdict::{DeviceShortfall, FitVerdict},
    services::{detail::ServiceDetail, list::ServicesResponse},
};
use ananke_proxy::InflightGuard;
use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use common::{
    TestHarness, build_harness_with_snapshot,
    gpu::{GIB, gpu_service, one_gpu},
};
use smol_str::SmolStr;
use tokio::time::sleep;
use tower::util::ServiceExt;

/// `b`'s deficit while `a`'s 16 GiB pledge holds the 24 GiB card.
fn blocked_by_a() -> Vec<DeviceShortfall> {
    vec![DeviceShortfall {
        device: "gpu:0".into(),
        requested_bytes: 16 * GIB,
        available_bytes: 8 * GIB,
    }]
}

fn does_not_fit() -> FitVerdict {
    FitVerdict::DoesNotFit {
        shortfalls: blocked_by_a(),
    }
}

fn needs_eviction() -> FitVerdict {
    FitVerdict::NeedsEviction {
        shortfalls: blocked_by_a(),
    }
}

/// A service that stays loaded for the whole test once started.
fn long_lived(name: &str) -> ServiceConfig {
    let mut svc = gpu_service(name);
    svc.idle_timeout_ms = 3_600_000;
    svc
}

async fn call(h: &TestHarness, method: &str, uri: &str) -> Vec<u8> {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let response = ananke::api::management::router(h.state.clone())
        .oneshot(request)
        .await
        .unwrap();
    assert!(
        response.status().is_success(),
        "{uri}: {}",
        response.status()
    );
    to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap()
        .to_vec()
}

/// `b`'s verdict, which the list and the detail must agree on.
async fn verdict_of_b(h: &TestHarness) -> FitVerdict {
    let list: ServicesResponse =
        serde_json::from_slice(&call(h, "GET", "/api/services").await).unwrap();
    let b = list.services.into_iter().find(|s| s.name == "b").unwrap();
    let detail: ServiceDetail =
        serde_json::from_slice(&call(h, "GET", "/api/services/b").await).unwrap();
    assert_eq!(
        b.fit_verdict,
        detail.placement_preview.map(|preview| preview.verdict),
        "the list and the detail disagree"
    );
    b.fit_verdict.unwrap()
}

/// Check `b` while `a` has a request in flight, and let the request finish.
async fn a_serves_a_request(h: &TestHarness) {
    let _request = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("a")));
    assert_eq!(verdict_of_b(h).await, does_not_fit());
}

/// A harness with `a` loaded, idle, and blocking `b`.
async fn blocked_harness() -> TestHarness {
    let h = build_harness_with_snapshot(vec![long_lived("a"), long_lived("b")], one_gpu(24 * GIB))
        .await;
    call(&h, "POST", "/api/services/a/start").await;
    assert_eq!(
        verdict_of_b(&h).await,
        needs_eviction(),
        "nothing is held before the first does_not_fit"
    );
    h
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn hold_expires_after_the_peer_has_been_idle_for_30_seconds() {
    let h = blocked_harness().await;
    a_serves_a_request(&h).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit());

    sleep(Duration::from_secs(29)).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit());

    sleep(Duration::from_secs(1)).await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_peer_that_is_busy_again_restarts_the_hold() {
    let h = blocked_harness().await;
    a_serves_a_request(&h).await;
    sleep(Duration::from_secs(20)).await;
    a_serves_a_request(&h).await;

    // 49 seconds after the first request, and 29 after the second.
    sleep(Duration::from_secs(29)).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit());

    sleep(Duration::from_secs(1)).await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_fit_is_reported_at_once_and_ends_the_hold() {
    let h = blocked_harness().await;
    let start = tokio::time::Instant::now();
    a_serves_a_request(&h).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit());

    call(&h, "POST", "/api/services/a/stop").await;
    assert_eq!(verdict_of_b(&h).await, FitVerdict::Fits);

    // Reloading `a` blocks `b` again. The earlier hold must not come back.
    call(&h, "POST", "/api/services/a/start").await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction());
    assert!(
        start.elapsed() < Duration::from_secs(30),
        "the hold must have ended early, not expired"
    );
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_removed_from_the_config_loses_its_hold() {
    let h = blocked_harness().await;
    a_serves_a_request(&h).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit());

    let with_b = EffectiveConfig::clone(&h.state.config.effective());
    let mut without_b = with_b.clone();
    without_b.services.retain(|svc| svc.name != "b");
    h.state.config.swap_effective_for_test(without_b);
    // Only `a` is previewed here, so this also covers pruning on behalf of
    // another service.
    call(&h, "GET", "/api/services").await;

    h.state.config.swap_effective_for_test(with_b);
    assert_eq!(verdict_of_b(&h).await, needs_eviction());
    h.cleanup().await;
}
