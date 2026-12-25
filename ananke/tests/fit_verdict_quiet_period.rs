//! Integration test: a fit verdict counts a peer as busy until 30 seconds
//! after its last request, so it stays put while requests come and go. It
//! depends on nothing else from the past: not on earlier verdicts, and not on
//! whether anyone read one.
//!
//! In every test `b` wants a 24 GiB card that its peers already occupy. All
//! waits are on paused time.
#![cfg(feature = "test-fakes")]

mod common;

use std::time::Duration;

use ananke::config::{AllocationMode, DeviceSlot, EffectiveConfig, ServiceConfig};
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
    single_gpu::{GIB, gpu_service, one_gpu},
};
use smol_str::SmolStr;
use tokio::time::sleep;
use tower::util::ServiceExt;

/// A service of `gib` that stays loaded for the whole test once started.
fn sized(name: &str, gib: u64) -> ServiceConfig {
    let mut svc = gpu_service(name);
    svc.placement_override = [(DeviceSlot::Gpu(0), gib * 1024)].into();
    svc.idle_timeout_ms = Some(3_600_000);
    svc
}

/// Load every service but `b` onto the empty card, then let the sampler see
/// `free_gib` left.
async fn load_peers(services: Vec<ServiceConfig>, free_gib: u64) -> TestHarness {
    let peers: Vec<_> = services
        .iter()
        .map(|svc| svc.name.clone())
        .filter(|name| name != "b")
        .collect();
    let h = build_harness_with_snapshot(services, one_gpu(24 * GIB)).await;
    for peer in peers {
        call(&h, "POST", &format!("/api/services/{peer}/start")).await;
    }
    *h.state.snapshot.write() = one_gpu(free_gib * GIB);
    h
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

/// A request to `a`, in flight until the guard drops.
fn request_to_a(h: &TestHarness) -> InflightGuard {
    InflightGuard::new(h.state.inflight.counter(&SmolStr::new("a")))
}

fn edit_b(h: &TestHarness, edit: impl Fn(&mut ServiceConfig)) {
    let mut config = EffectiveConfig::clone(&h.state.config.effective());
    config
        .services
        .iter_mut()
        .filter(|svc| svc.name == "b")
        .for_each(edit);
    h.state.config.swap_effective_for_test(config);
}

fn short(requested_gib: u64, available_gib: u64) -> Vec<DeviceShortfall> {
    vec![DeviceShortfall {
        device: "gpu:0".into(),
        requested_bytes: requested_gib * GIB,
        available_bytes: available_gib * GIB,
    }]
}

fn does_not_fit(requested_gib: u64, available_gib: u64) -> FitVerdict {
    FitVerdict::DoesNotFit {
        shortfalls: short(requested_gib, available_gib),
    }
}

fn needs_eviction(requested_gib: u64, available_gib: u64) -> FitVerdict {
    FitVerdict::NeedsEviction {
        shortfalls: short(requested_gib, available_gib),
    }
}

/// `c` never serves a request, so it is evictable throughout and evicting it
/// is not enough. That makes the shortfall after evictions (12 GiB available)
/// differ from the one before them (8 GiB), and the test would see the numbers
/// alternate as well as the kind.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn verdict_and_shortfalls_hold_steady_while_a_peer_serves_requests() {
    let h = load_peers(vec![sized("a", 12), sized("c", 4), sized("b", 16)], 8).await;
    for _ in 0..5 {
        let request = request_to_a(&h);
        assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 12), "a is busy");
        sleep(Duration::from_secs(5)).await;
        drop(request);
        assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 12), "a is idle");
        sleep(Duration::from_secs(20)).await;
    }
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_peer_becomes_evictable_30_seconds_after_its_last_request() {
    let h = load_peers(vec![sized("a", 16), sized("b", 16)], 8).await;
    assert_eq!(
        verdict_of_b(&h).await,
        needs_eviction(16, 8),
        "a peer that has served nothing is idle"
    );

    drop(request_to_a(&h));
    sleep(Duration::from_secs(20)).await;
    drop(request_to_a(&h));

    // 49 seconds after the first request, and 29 after the second.
    sleep(Duration::from_secs(29)).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 8));

    sleep(Duration::from_secs(1)).await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    h.cleanup().await;
}

/// `b` is configured larger than the card, which no eviction can solve.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_config_edit_that_fixes_a_service_shows_at_once() {
    let h = load_peers(vec![sized("a", 16), sized("b", 32)], 8).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit(32, 24));

    edit_b(&h, |b| {
        b.placement_override = [(DeviceSlot::Gpu(0), 16 * 1024)].into();
    });
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    h.cleanup().await;
}

/// `a`'s pledge goes as soon as it stops, and its memory shows as free only on
/// the next sample. `b` really does not fit in between, but nothing was busy,
/// so the sample settles it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_idle_peer_unloading_blocks_only_until_the_next_sample() {
    let h = load_peers(vec![sized("a", 10), sized("c", 10), sized("b", 16)], 4).await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 4));

    call(&h, "POST", "/api/services/a/stop").await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 14));

    *h.state.snapshot.write() = one_gpu(14 * GIB);
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 14));
    h.cleanup().await;
}

/// Nobody reads a verdict while `a` is busy, so only `a`'s own state can say
/// that it was.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_verdict_does_not_depend_on_earlier_reads() {
    let h = load_peers(vec![sized("a", 16), sized("b", 16)], 8).await;
    let request = request_to_a(&h);
    sleep(Duration::from_secs(60)).await;
    drop(request);

    sleep(Duration::from_secs(10)).await;
    assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 8));

    sleep(Duration::from_secs(20)).await;
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    h.cleanup().await;
}

/// Priority and dynamic allocation make a peer evictable whatever its
/// requests, so the quiet period must not get in their way.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_peer_that_is_evictable_while_busy_needs_no_quiet_period() {
    let h = load_peers(vec![sized("a", 16), sized("b", 16)], 8).await;
    let request = request_to_a(&h);
    assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 8));
    edit_b(&h, |b| b.priority += 1);
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    drop(request);
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    h.cleanup().await;

    let mut a = sized("a", 16);
    a.allocation_mode = AllocationMode::Dynamic {
        min_mb: 1024,
        max_mb: 16 * 1024,
        min_borrower_runtime_ms: 60_000,
    };
    let h = load_peers(vec![a, sized("b", 16)], 8).await;
    let request = request_to_a(&h);
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    drop(request);
    assert_eq!(verdict_of_b(&h).await, needs_eviction(16, 8));
    h.cleanup().await;
}

/// Only the verdict waits. A start evicts `a` the moment its request ends.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn admission_does_not_wait_for_the_quiet_period() {
    let h = load_peers(vec![sized("a", 16), sized("b", 16)], 8).await;
    drop(request_to_a(&h));
    assert_eq!(verdict_of_b(&h).await, does_not_fit(16, 8));

    call(&h, "POST", "/api/services/b/start").await;
    let peek = |name: &str| h.state.registry.get(name).unwrap().peek();
    assert!(peek("a").pid.is_none(), "a must have been evicted");
    assert!(peek("b").pid.is_some(), "b must be running");
    assert_eq!(verdict_of_b(&h).await, FitVerdict::Fits);
    h.cleanup().await;
}
