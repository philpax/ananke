//! Integration tests for manual reservations: placing one evicts whatever
//! services are in the way, holds its memory against later starts, survives
//! a reload from the database, and releases the memory when removed.
#![cfg(feature = "test-fakes")]

mod common;

use std::{collections::BTreeMap, sync::atomic::Ordering, time::Duration};

use ananke::{
    api::{management, openai},
    config::{AllocationMode, DeviceSlot, Lifecycle, PlacementPolicy},
    supervise::{
        EnsureResponse, EnsureSource, StartOutcome, drain::DrainReason, state::ServiceState,
    },
};
use ananke_api::{
    events::Event,
    reservations::{CreateReservationResponse, ReservationsResponse},
    shared::ServiceStateKind,
};
use ananke_placement::devices::{CpuSnapshot, DeviceSnapshot, GpuSnapshot};
use ananke_proxy::InflightGuard;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{build_harness, minimal_llama_service};
use smol_str::SmolStr;
use tower::util::ServiceExt;

const GIB: u64 = 1024 * 1024 * 1024;

fn cpu_snapshot(gib: u64) -> DeviceSnapshot {
    DeviceSnapshot {
        gpus: Vec::new(),
        cpu: Some(CpuSnapshot {
            total_bytes: gib * GIB,
            available_bytes: gib * GIB,
        }),
        taken_at_ms: 0,
    }
}

/// A CPU service pledging `gib` GiB.
fn service(name: &str, gib: u64) -> ananke::config::ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_override.clear();
    svc.placement_override.insert(DeviceSlot::Cpu, gib * 1024);
    svc
}

fn gpu_snapshot(gib: u64) -> DeviceSnapshot {
    DeviceSnapshot {
        gpus: vec![GpuSnapshot {
            id: 0,
            name: "GPU 0".into(),
            total_bytes: gib * GIB,
            driver_reserved_bytes: 0,
            free_bytes: gib * GIB,
        }],
        ..cpu_snapshot(64)
    }
}

/// A GPU service with a static `gib` GiB reservation. Unlike [`service`], it
/// goes through the packer, so it evicts on the packing path.
fn gpu_service(name: &str, gib: u64) -> ananke::config::ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.placement_override.clear();
    svc.placement_policy = PlacementPolicy::GpuOnly;
    svc.allocation_mode = AllocationMode::Static {
        reserve_mb: gib * 1024,
    };
    svc
}

/// Let `svc` keep in-flight requests for longer than any test runs, so a
/// held guard is what decides when its drain ends.
fn drains_only_when_quiet(mut svc: ananke::config::ServiceConfig) -> ananke::config::ServiceConfig {
    svc.max_request_duration_ms = 600_000;
    svc.drain_timeout_ms = 0;
    svc
}

/// The reservations and allocation table of a daemon that starts from
/// `state`'s database. Both begin empty; boot loads them.
async fn after_restart(
    state: &ananke::daemon::app_state::AppState,
) -> ananke::daemon::app_state::AppState {
    let mut state = state.clone();
    state.reservations = ananke::reservations::ReservationStore::default();
    state.allocations = std::sync::Arc::new(parking_lot::Mutex::new(Default::default()));
    ananke::reservations::load(&state).await.unwrap();
    state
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

fn state_of(state: &ananke::daemon::app_state::AppState, name: &str) -> ServiceState {
    state.registry.get(name).unwrap().peek_state()
}

fn holds(state: &ananke::daemon::app_state::AppState, name: &str) -> bool {
    state.allocations.lock().contains_key(name)
}

/// Whether a start that `response` accepted went on to run.
async fn started(response: EnsureResponse) -> bool {
    match response {
        EnsureResponse::AlreadyRunning => true,
        EnsureResponse::Waiting { mut rx } => {
            let outcome = tokio::time::timeout(Duration::from_secs(30), rx.recv()).await;
            matches!(outcome.unwrap().unwrap(), StartOutcome::Ok)
        }
        EnsureResponse::QueueFull | EnsureResponse::Unavailable(_) => false,
    }
}

async fn send(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<String>,
) -> (StatusCode, String) {
    let mut req = Request::builder().method(method).uri(uri);
    if body.is_some() {
        req = req.header("content-type", "application/json");
    }
    let resp = app
        .oneshot(
            req.body(body.map(Body::from).unwrap_or_else(Body::empty))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap_or_default();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn chat(state: &ananke::daemon::app_state::AppState, model: &str) -> (StatusCode, String) {
    send(
        openai::router(state.clone()),
        "POST",
        "/v1/chat/completions",
        Some(format!(r#"{{"model":"{model}","messages":[]}}"#)),
    )
    .await
}

async fn reserve(state: &ananke::daemon::app_state::AppState, body: &str) -> (StatusCode, String) {
    send(
        management::router(state.clone()),
        "POST",
        "/api/reservations",
        Some(body.to_string()),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn reservation_evicts_idle_service_and_holds_its_memory_until_removed() {
    let h = build_harness(vec![service("alpha", 10)]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);

    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK, "alpha should load: {body}");

    // 15 GiB with alpha's 10 pledged leaves 5; 8 needs alpha gone. Alpha
    // is running with nothing in flight, so it counts as idle.
    let (st, body) = reserve(
        &h.state,
        &format!(r#"{{"devices":{{"cpu":{}}},"label":"train"}}"#, 8 * GIB),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(created.evicted, vec!["alpha".to_string()]);
    assert_eq!(created.reservation.label.as_deref(), Some("train"));
    assert_eq!(created.reservation.devices["cpu"], 8 * GIB);
    assert!(
        h.state.allocations.lock().get("alpha").is_none(),
        "the response waits for the evicted service to stop"
    );

    // Alpha cannot come back while the reservation holds the memory, and
    // cannot evict it.
    let (st, body) = chat(&h.state, "alpha").await;
    assert_ne!(
        st,
        StatusCode::OK,
        "alpha must not fit beside the reservation: {body}"
    );

    let (st, body) = send(
        management::router(h.state.clone()),
        "GET",
        "/api/reservations",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let listed: ReservationsResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(listed.manual, vec![created.reservation.clone()]);
    assert!(listed.services.is_empty(), "{listed:?}");

    let (st, body) = send(
        management::router(h.state.clone()),
        "GET",
        "/api/devices",
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        body.contains(&format!(r#""reservation":{}"#, created.reservation.id)),
        "{body}"
    );

    let uri = format!("/api/reservations/{}", created.reservation.id);
    let (st, _) = send(management::router(h.state.clone()), "DELETE", &uri, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let (st, _) = send(management::router(h.state.clone()), "DELETE", &uri, None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(
        st,
        StatusCode::OK,
        "alpha should load once the memory is released: {body}"
    );

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn busy_and_persistent_services_at_top_priority_are_evicted() {
    let mut alpha = service("alpha", 10);
    alpha.priority = 255;
    let mut beta = service("beta", 10);
    beta.priority = 255;
    beta.lifecycle = ananke::config::Lifecycle::Persistent;
    let h = build_harness(vec![alpha, beta]).await;
    *h.state.snapshot.write() = cpu_snapshot(30);
    for name in ["alpha", "beta"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }

    let busy = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("alpha")));
    let (st, body) = reserve(
        &h.state,
        &format!(r#"{{"devices":{{"cpu":{}}},"wait":false}}"#, 25 * GIB),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    let mut evicted = created.evicted.clone();
    evicted.sort();
    assert_eq!(evicted, vec!["alpha".to_string(), "beta".to_string()]);
    drop(busy);

    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while ["alpha", "beta"]
            .iter()
            .any(|name| h.state.allocations.lock().contains_key(*name))
        {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("both evicted services stop");

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn reservation_that_fits_evicts_nothing_and_requests_are_validated() {
    let h = build_harness(vec![service("alpha", 4)]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, _) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK);

    let (st, body) = reserve(&h.state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 8 * GIB)).await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert!(created.evicted.is_empty());
    assert!(h.state.allocations.lock().get("alpha").is_some());

    for bad in [
        r#"{"devices":{}}"#.to_string(),
        r#"{"devices":{"gpu:0":1}}"#.to_string(),
        r#"{"devices":{"tpu":1}}"#.to_string(),
        r#"{"devices":{"cpu":0}}"#.to_string(),
        format!(r#"{{"devices":{{"cpu":{}}}}}"#, 16 * GIB),
        r#"{"devices":{"cpu":1},"ttl":"1h"}"#.to_string(),
        r#"{"devices":{"cpu":1},"priority":50}"#.to_string(),
        "not json".to_string(),
    ] {
        let (st, body) = reserve(&h.state, &bad).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}: {body}");
    }

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn stored_reservations_are_restored_into_the_allocation_table() {
    let h = build_harness(vec![]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, body) = reserve(&h.state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 3 * GIB)).await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();

    let state = after_restart(&h.state).await;
    assert_eq!(state.reservations.list(), vec![created.reservation.clone()]);
    let key = SmolStr::new(format!("reservation:{}", created.reservation.id));
    assert_eq!(
        state
            .allocations
            .lock()
            .get(&key)
            .and_then(|row| row.get(&DeviceSlot::Cpu))
            .copied(),
        Some(3 * 1024)
    );

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn without_wait_the_reply_comes_before_the_evicted_service_stops() {
    let h = build_harness(vec![drains_only_when_quiet(service("alpha", 10))]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK, "{body}");

    // Alpha cannot stop while the guard is held, so a reply that waited for
    // it would never arrive.
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("alpha")));
    let (st, body) = tokio::time::timeout(
        Duration::from_secs(5),
        reserve(
            &h.state,
            &format!(r#"{{"devices":{{"cpu":{}}},"wait":false}}"#, 8 * GIB),
        ),
    )
    .await
    .expect("the reply does not wait for alpha to stop");
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(created.evicted, vec!["alpha".to_string()]);

    // The reservation holds its memory at once; alpha drains behind it.
    let key = format!("reservation:{}", created.reservation.id);
    assert!(holds(&h.state, &key));
    assert!(holds(&h.state, "alpha"), "alpha is still running");

    drop(guard);
    until("alpha stops after the reply", || !holds(&h.state, "alpha")).await;
    assert!(holds(&h.state, &key));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn every_eviction_finishes_after_the_request_is_gone() {
    let names = ["alpha", "beta"];
    let h = build_harness(
        names
            .iter()
            .map(|name| drains_only_when_quiet(service(name, 10)))
            .collect(),
    )
    .await;
    *h.state.snapshot.write() = cpu_snapshot(30);
    for name in names {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }

    let guards = names.map(|name| InflightGuard::new(h.state.inflight.counter(&name.into())));
    let placing = tokio::spawn({
        let state = h.state.clone();
        async move { reserve(&state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 25 * GIB)).await }
    });
    until("an eviction begins", || {
        names
            .iter()
            .any(|name| state_of(&h.state, name) == ServiceState::Draining)
    })
    .await;

    // The client gives up waiting, which drops the request.
    placing.abort();
    assert!(
        placing.await.unwrap_err().is_cancelled(),
        "the reply waits for both services to stop"
    );

    drop(guards);
    until("both evicted services stop", || {
        !names.iter().any(|name| holds(&h.state, name))
    })
    .await;
    assert!(holds(&h.state, "reservation:1"));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_start_that_waited_out_a_drain_does_not_overrun_a_reservation() {
    let mut peer = drains_only_when_quiet(gpu_service("peer", 20));
    peer.priority = 10;
    let mut starter = gpu_service("starter", 20);
    starter.priority = 90;
    let h = build_harness(vec![peer, starter]).await;
    *h.state.snapshot.write() = gpu_snapshot(30);
    let (st, body) = chat(&h.state, "peer").await;
    assert_eq!(st, StatusCode::OK, "{body}");

    // `starter` outranks the busy `peer`, plans to replace it, and waits for
    // it to drain. The guard holds it there with its plan already made.
    let busy = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("peer")));
    let handle = h.state.registry.get("starter").unwrap();
    let start = tokio::spawn(async move { handle.ensure(EnsureSource::UserRequest).await });
    until("peer drains for starter", || {
        state_of(&h.state, "peer") == ServiceState::Draining
    })
    .await;

    // A reservation claims the memory the plan counted on.
    h.state.allocations.lock().insert(
        SmolStr::new("reservation:1"),
        BTreeMap::from([(DeviceSlot::Gpu(0), 25 * 1024)]),
    );
    drop(busy);

    let response = start.await.unwrap().unwrap();
    assert!(
        !started(response).await,
        "starter must not run beside the reservation"
    );
    assert!(!holds(&h.state, "peer") && !holds(&h.state, "starter"));

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn no_start_takes_the_memory_released_between_victims() {
    let mut watched = service("watched", 10);
    watched.lifecycle = Lifecycle::Persistent;
    let h = build_harness(vec![
        watched,
        drains_only_when_quiet(service("busy", 10)),
        service("newcomer", 10),
    ])
    .await;
    *h.state.snapshot.write() = cpu_snapshot(30);
    for name in ["watched", "busy"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }

    // The reservation needs both services gone. The guard keeps `busy`
    // draining, so `watched` stops first and its 10 GiB are released alone.
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("busy")));
    let placing = tokio::spawn({
        let state = h.state.clone();
        async move { reserve(&state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 25 * GIB)).await }
    });
    until("one victim has stopped and the other is draining", || {
        !holds(&h.state, "watched") && state_of(&h.state, "busy") == ServiceState::Draining
    })
    .await;

    // The persistent watcher brings `watched` back as soon as it is dormant,
    // and a request can start any other service.
    let mut attempts = Vec::new();
    for (name, source) in [
        ("watched", EnsureSource::BackgroundWatcher),
        ("newcomer", EnsureSource::UserRequest),
    ] {
        let handle = h.state.registry.get(name).unwrap();
        attempts.push((name, handle.ensure(source).await.unwrap()));
    }
    for name in ["watched", "newcomer"] {
        assert!(!holds(&h.state, name), "{name} took the released memory");
    }

    drop(guard);
    let (st, body) = placing.await.unwrap();
    assert_eq!(st, StatusCode::CREATED, "{body}");
    for (name, response) in attempts {
        assert!(!started(response).await, "{name} started");
    }
    let table = h.state.allocations.lock().clone();
    assert_eq!(table.len(), 1, "only the reservation is pledged: {table:?}");
    assert!(table.contains_key("reservation:1"), "{table:?}");

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_daemon_that_stops_while_victims_drain_restores_the_reservation() {
    let h = build_harness(vec![drains_only_when_quiet(service("alpha", 10))]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK, "{body}");

    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("alpha")));
    let placing = tokio::spawn({
        let state = h.state.clone();
        async move { reserve(&state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 8 * GIB)).await }
    });
    until("alpha is draining", || {
        state_of(&h.state, "alpha") == ServiceState::Draining
    })
    .await;

    // What the next daemon finds if this one stops now.
    let restarted = after_restart(&h.state).await;
    assert_eq!(restarted.reservations.list().len(), 1);
    assert!(holds(&restarted, "reservation:1"));

    drop(guard);
    let (st, body) = placing.await.unwrap();
    assert_eq!(st, StatusCode::CREATED, "{body}");

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dynamic_service_that_is_serving_outlasts_an_idle_one() {
    let mut balloon = service("balloon", 10);
    balloon.allocation_mode = AllocationMode::Dynamic {
        min_mb: 2 * 1024,
        max_mb: 10 * 1024,
        min_borrower_runtime_ms: 60_000,
    };
    let h = build_harness(vec![balloon, service("quiet", 10)]).await;
    *h.state.snapshot.write() = cpu_snapshot(25);
    // `balloon` is used first, so recency alone would pick it.
    for name in ["balloon", "quiet"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }

    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("balloon")));
    let (st, body) = reserve(
        &h.state,
        &format!(r#"{{"devices":{{"cpu":{}}},"wait":false}}"#, 15 * GIB),
    )
    .await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(created.evicted, vec!["quiet".to_string()]);

    drop(guard);
    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_device_has_one_name_and_one_amount() {
    let h = build_harness(vec![]).await;
    *h.state.snapshot.write() = gpu_snapshot(24);
    for bad in [
        // `gpu:0` under a second name, alone and beside the first.
        r#"{"devices":{"gpu:00":1073741824}}"#,
        r#"{"devices":{"gpu:+0":1073741824}}"#,
        r#"{"devices":{"gpu:0":8589934592,"gpu:00":1073741824}}"#,
        r#"{"devices":{"gpu:0":8589934592,"gpu:0":1073741824}}"#,
    ] {
        let (st, body) = reserve(&h.state, bad).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{bad}: {body}");
    }
    assert!(h.state.allocations.lock().is_empty());

    h.cleanup().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_whole_device_can_be_reserved() {
    let h = build_harness(vec![]).await;
    // Host RAM is a whole number of KiB, and rarely of MiB.
    let total = 15 * GIB + 700 * 1024;
    let mut snapshot = cpu_snapshot(16);
    snapshot.cpu = Some(CpuSnapshot {
        total_bytes: total,
        available_bytes: total,
    });
    *h.state.snapshot.write() = snapshot;

    let (st, body) = reserve(&h.state, &format!(r#"{{"devices":{{"cpu":{total}}}}}"#)).await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(created.reservation.devices["cpu"], 15 * GIB);

    h.cleanup().await;
}

/// Place a reservation of `gib` GiB of host RAM without waiting.
async fn reserve_now(state: &ananke::daemon::app_state::AppState, gib: u64) -> Vec<String> {
    let body = format!(r#"{{"devices":{{"cpu":{}}},"wait":false}}"#, gib * GIB);
    let (st, body) = reserve(state, &body).await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    created.evicted
}

async fn listed(state: &ananke::daemon::app_state::AppState) -> ReservationsResponse {
    let app = management::router(state.clone());
    let (st, body) = send(app, "GET", "/api/reservations", None).await;
    assert_eq!(st, StatusCode::OK, "{body}");
    serde_json::from_str(&body).unwrap()
}

async fn ensure(h: &common::TestHarness, name: &str) -> EnsureResponse {
    let handle = h.state.registry.get(name).unwrap();
    handle.ensure(EnsureSource::UserRequest).await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_start_that_fits_beside_a_reservation_does_not_wait_for_its_evictions() {
    let h = build_harness(vec![
        drains_only_when_quiet(service("victim", 10)),
        service("idle", 2),
        service("small", 5),
    ])
    .await;
    *h.state.snapshot.write() = cpu_snapshot(24);
    for name in ["victim", "idle"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("victim")));
    assert_eq!(reserve_now(&h.state, 16).await, vec!["victim"]);

    // 16 GiB are reserved, 10 of them still in the victim's hands, and 2 are
    // with `idle`. The rest is free, so nobody has to make room for `small`.
    assert!(started(ensure(&h, "small").await).await);
    assert_eq!(state_of(&h.state, "victim"), ServiceState::Draining);
    assert_eq!(state_of(&h.state, "idle"), ServiceState::Running);

    drop(guard);
    until("victim is gone", || !holds(&h.state, "victim")).await;
    h.cleanup().await;
}

/// `anankectl reserve` waits for as long as an evicted service is listed as
/// draining, though the reservation has taken its pledge over.
#[tokio::test(flavor = "multi_thread")]
async fn an_evicted_service_is_listed_as_draining_until_it_is_gone() {
    let h = build_harness(vec![drains_only_when_quiet(service("alpha", 10))]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("alpha")));

    reserve_now(&h.state, 12).await;
    let now = listed(&h.state).await;
    assert_eq!(now.services.len(), 1);
    assert_eq!(now.services[0].service, "alpha");
    assert_eq!(now.services[0].state, ServiceStateKind::Draining);
    assert_eq!(now.services[0].devices, BTreeMap::new());

    drop(guard);
    until("alpha is gone", || !holds(&h.state, "alpha")).await;
    assert_eq!(listed(&h.state).await.services, vec![]);
    h.cleanup().await;
}

/// A drain cannot be called back, so a victim outlives a reservation that is
/// removed at once, and needs its pledge again until it has stopped.
#[tokio::test(flavor = "multi_thread")]
async fn removing_a_reservation_returns_the_pledges_of_services_still_stopping() {
    let h = build_harness(vec![
        drains_only_when_quiet(service("busy", 10)),
        service("quiet", 4),
        service("newcomer", 10),
    ])
    .await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    for name in ["busy", "quiet"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }
    let pledged = |name: &str| {
        let table = h.state.allocations.lock();
        table.get(name).map(|row| row[&DeviceSlot::Cpu] / 1024)
    };
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("busy")));
    reserve_now(&h.state, 12).await;
    until("quiet is gone", || !holds(&h.state, "quiet")).await;
    assert_eq!(
        pledged("busy"),
        Some(2),
        "4 GiB came from quiet, 8 from busy"
    );

    // `quiet` has stopped and is up again, on a pledge of its own.
    h.state.allocations.lock().remove("reservation:1");
    assert!(started(ensure(&h, "quiet").await).await);
    let app = management::router(h.state.clone());
    let (st, _) = send(app, "DELETE", "/api/reservations/1", None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    assert_eq!(pledged("busy"), Some(10));
    assert_eq!(pledged("quiet"), Some(4));

    let refused = ensure(&h, "newcomer").await;
    assert!(
        !holds(&h.state, "newcomer"),
        "took memory `busy` still uses"
    );
    drop(guard);
    drop(refused);
    until("busy is gone", || !holds(&h.state, "busy")).await;
    h.cleanup().await;
}

/// A start that is waiting for its own victims looks idle, but callers are
/// waiting on it, as they are on one that is loading.
#[tokio::test(flavor = "multi_thread")]
async fn an_idle_service_is_evicted_before_a_start_that_is_making_room() {
    let [mut victim, mut quiet, mut starter] = [("victim", 10), ("quiet", 10), ("starter", 15)]
        .map(|(name, gib)| drains_only_when_quiet(service(name, gib)));
    (victim.priority, starter.priority, quiet.priority) = (10, 90, 95);
    let h = build_harness(vec![victim, quiet, starter]).await;
    *h.state.snapshot.write() = cpu_snapshot(30);
    for name in ["victim", "quiet"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{name}: {body}");
    }
    // Only `victim` may be evicted for `starter` while both are busy.
    let busy = ["victim", "quiet"]
        .map(|name| InflightGuard::new(h.state.inflight.counter(&SmolStr::new(name))));
    let handle = h.state.registry.get("starter").unwrap();
    let start = tokio::spawn(async move { handle.ensure(EnsureSource::UserRequest).await });
    until("starter is making room", || holds(&h.state, "starter")).await;
    assert_eq!(state_of(&h.state, "starter"), ServiceState::Idle);
    let [victim, quiet] = busy;
    drop(quiet);

    // 5 GiB short, which either `quiet` or `starter` would cover.
    assert_eq!(reserve_now(&h.state, 10).await, vec!["quiet"]);

    drop(victim);
    assert!(started(start.await.unwrap().unwrap()).await);
    h.cleanup().await;
}

/// The reservation's own drain waits for the start it evicts, and that start
/// for its victim, so the reply still means that the memory is free.
#[tokio::test(flavor = "multi_thread")]
async fn a_start_that_is_making_room_gives_it_up_to_a_reservation() {
    let mut victim = drains_only_when_quiet(service("victim", 10));
    let mut starter = service("starter", 10);
    (victim.priority, starter.priority) = (10, 90);
    let h = build_harness(vec![victim, starter]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let (st, body) = chat(&h.state, "victim").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("victim")));
    let handle = h.state.registry.get("starter").unwrap();
    let start = tokio::spawn(async move { handle.ensure(EnsureSource::UserRequest).await });
    until("starter is making room", || holds(&h.state, "starter")).await;

    let placing = tokio::spawn({
        let state = h.state.clone();
        async move { reserve(&state, &format!(r#"{{"devices":{{"cpu":{}}}}}"#, 12 * GIB)).await }
    });
    until("the reservation is in place", || {
        holds(&h.state, "reservation:1")
    })
    .await;
    assert!(!placing.is_finished(), "the victim still has the memory");

    drop(guard);
    let (st, body) = placing.await.unwrap();
    assert_eq!(st, StatusCode::CREATED, "{body}");
    assert!(!holds(&h.state, "victim"));
    assert!(!started(start.await.unwrap().unwrap()).await);
    let table = h.state.allocations.lock().clone();
    assert_eq!(table.len(), 1, "only the reservation is pledged: {table:?}");

    h.cleanup().await;
}

/// `gamma` cannot start while `beta` is on its port, and `beta` has a request to
/// finish. That claims no memory and is no failure of `gamma`, and a reservation
/// waits for neither of them.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_is_refused_its_port_does_not_hold_up_a_reservation() {
    let beta = drains_only_when_quiet(service("beta", 2));
    let (mut delta, mut gamma) = (service("delta", 10), service("gamma", 10));
    (delta.priority, gamma.priority) = (10, 90);
    gamma.auto_restart.max_restarts = 1;
    let h = build_harness(vec![beta, delta, gamma]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    for name in ["beta", "delta"] {
        let (st, body) = chat(&h.state, name).await;
        assert_eq!(st, StatusCode::OK, "{body}");
    }
    let mut services = h.state.config.effective().services.clone();
    services[2].private_port = services[0].private_port;
    common::reload(&h, services, &[]);
    let guard = InflightGuard::new(h.state.inflight.counter(&SmolStr::new("beta")));
    let beta = h.state.registry.get("beta").unwrap();
    tokio::spawn(async move { beta.begin_drain(DrainReason::UserKilled).await });
    until("beta is stopping", || {
        state_of(&h.state, "beta") == ServiceState::Draining
    })
    .await;

    let (st, body) = chat(&h.state, "gamma").await;
    assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("in use by service beta"), "{body}");
    assert_eq!(state_of(&h.state, "gamma"), ServiceState::Idle);
    assert!(holds(&h.state, "delta") && !holds(&h.state, "gamma"));

    let body = format!(r#"{{"devices":{{"cpu":{}}}}}"#, 12 * GIB);
    let (st, body) = reserve(&h.state, &body).await;
    assert_eq!(st, StatusCode::CREATED, "{body}");
    let created: CreateReservationResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(created.evicted, ["delta"]);
    assert_eq!(state_of(&h.state, "beta"), ServiceState::Draining);
    drop(guard);
    h.cleanup().await;
}

async fn get_json(state: &ananke::daemon::app_state::AppState, uri: &str) -> serde_json::Value {
    let (st, body) = send(management::router(state.clone()), "GET", uri, None).await;
    assert_eq!(st, StatusCode::OK, "{uri}: {body}");
    serde_json::from_str(&body).unwrap()
}

/// The device list is where the web UI says who holds the memory, and an id is
/// not what the operator called it.
#[tokio::test(flavor = "multi_thread")]
async fn devices_name_a_reservation_by_its_label() {
    let h = build_harness(vec![service("alpha", 2)]).await;
    *h.state.snapshot.write() = gpu_snapshot(24);
    let (st, body) = chat(&h.state, "alpha").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    for (label, device) in [(r#","label":"train""#, "gpu:0"), ("", "cpu")] {
        let body = format!(r#"{{"devices":{{"{device}":{GIB}}}{label}}}"#);
        let (st, body) = reserve(&h.state, &body).await;
        assert_eq!(st, StatusCode::CREATED, "{body}");
    }

    let devices = get_json(&h.state, "/api/devices").await;
    let mut held: Vec<_> = devices
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|device| device["reservations"].as_array().unwrap())
        .map(|row| (row["service"].as_str().unwrap(), row["label"].as_str()))
        .collect();
    held.sort();
    assert_eq!(
        held,
        [
            ("alpha", None),
            ("reservation:1", Some("train")),
            ("reservation:2", None),
        ]
    );

    h.cleanup().await;
}

/// A service that does not fit beside a reservation is shown as short of
/// memory, so the bar next to that has to show who has it.
#[tokio::test(flavor = "multi_thread")]
async fn a_placement_preview_counts_reserved_memory_as_taken() {
    let h = build_harness(vec![service("alpha", 4), service("beta", 3)]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let taken_by_others = async |name: &str| {
        let detail = get_json(&h.state, &format!("/api/services/{name}")).await;
        let device = &detail["placement_preview"]["devices"][0];
        device["used_by_others_bytes"].as_u64().unwrap() / GIB
    };
    assert_eq!(taken_by_others("alpha").await, 0);

    let (st, body) = chat(&h.state, "beta").await;
    assert_eq!(st, StatusCode::OK, "{body}");
    reserve_now(&h.state, 9).await;
    // Nothing uses the reserved memory yet, and `beta` has not filled its own.
    assert_eq!(taken_by_others("alpha").await, 12);
    assert_eq!(taken_by_others("beta").await, 9, "without its own pledge");

    // Use beyond what is pledged counts as well, and is not added to it.
    if let Some(cpu) = &mut h.state.snapshot.write().cpu {
        cpu.available_bytes = 2 * GIB;
    }
    assert_eq!(taken_by_others("alpha").await, 13);

    h.cleanup().await;
}

/// Neither a start that a reservation stops nor one that it leaves no room for
/// went wrong, so neither uses up the starts that a service may fail. The
/// requests are turned away all the same, and count as such.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_reservation_in_the_way_of_a_start_is_not_a_failed_start() {
    let mut demo = service("demo", 10);
    demo.auto_restart.max_restarts = 1;
    let h = build_harness(vec![demo]).await;
    *h.state.snapshot.write() = cpu_snapshot(15);
    let mut events = h.state.events.subscribe();
    let id = h.state.db.resolve_service_id("demo").await.unwrap();

    // The child is up but not healthy yet, so the start is under way.
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    let start = ensure(&h, "demo").await;
    until("the child is up", || {
        h.state.registry.get("demo").unwrap().peek().pid.is_some()
    })
    .await;
    assert_eq!(state_of(&h.state, "demo"), ServiceState::Starting);
    assert_eq!(reserve_now(&h.state, 8).await, vec!["demo"]);
    assert!(!started(start).await);
    until("demo has stopped", || !holds(&h.state, "demo")).await;
    assert_eq!(state_of(&h.state, "demo"), ServiceState::Idle);

    h.echo_state.unhealthy.store(false, Ordering::Relaxed);
    for _ in 0..3 {
        let (st, body) = chat(&h.state, "demo").await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.contains("insufficient_capacity"), "{body}");
        assert_eq!(state_of(&h.state, "demo"), ServiceState::Idle);
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let query = h.state.db.query_request_metrics(id, 0, i64::MAX, i64::MAX);
            if query.await.unwrap().iter().any(|b| b.rejected_count == 3) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the rejected requests are counted");

    let failures = h.state.db.recent_service_failures(id.unwrap(), 10);
    assert!(failures.await.unwrap().is_empty());
    while let Ok(event) = events.try_recv() {
        assert!(!matches!(event, Event::StartFailed { .. }), "{event:?}");
    }

    let uri = "/api/reservations/1";
    let (st, _) = send(management::router(h.state.clone()), "DELETE", uri, None).await;
    assert_eq!(st, StatusCode::NO_CONTENT);
    let (st, body) = chat(&h.state, "demo").await;
    assert_eq!(st, StatusCode::OK, "nothing keeps it from starting: {body}");
    h.cleanup().await;
}
