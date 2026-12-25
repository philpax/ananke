//! Integration test: a request turned away because its service cannot be
//! started counts as an error, and as nothing else. It has no latency, no
//! tokens, and no run, so it cannot drag an average down, make the service
//! look used, or get a healthy run restarted.
#![cfg(feature = "test-fakes")]

mod common;

use std::{sync::atomic::Ordering, time::Duration};

use ananke::{
    api::{management, openai},
    config::{AliasConfig, EffectiveConfig},
    supervise::{EnsureResponse, SupervisorCommand, SupervisorHandle, state::ServiceState},
};
use ananke_api::metrics::MetricsResponse;
use ananke_db::{History, MetricBucket, Rename};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{TestHarness, build_harness, free_port, minimal_llama_service, wait_until};
use tower::util::ServiceExt;

async fn send(app: Router, method: &str, uri: &str, body: &str) -> (StatusCode, String) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn chat(h: &TestHarness) -> StatusCode {
    chat_as(h, "demo").await.0
}

async fn chat_as(h: &TestHarness, model: &str) -> (StatusCode, String) {
    let body = format!(r#"{{"model":"{model}","messages":[]}}"#);
    let app = openai::router(h.state.clone());
    send(app, "POST", "/v1/chat/completions", &body).await
}

/// Everything recorded for `demo`, in one bucket, once `count` requests are.
async fn recorded(h: &TestHarness, count: i64) -> MetricBucket {
    recorded_for(h, service_id(h).await, count).await
}

async fn recorded_for(h: &TestHarness, id: i64, count: i64) -> MetricBucket {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let mut buckets = h
                .state
                .db
                .query_request_metrics(Some(id), 0, i64::MAX, i64::MAX)
                .await
                .unwrap();
            if let Some(b) = buckets.pop()
                && b.request_count >= count
            {
                return b;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the requests are recorded")
}

async fn service_id(h: &TestHarness) -> i64 {
    let id = h.state.db.resolve_service_id("demo").await.unwrap();
    id.unwrap()
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn rejections_are_errors_and_nothing_else() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    assert_eq!(chat(&h).await, StatusCode::OK);
    let run_id = h.supervisors[0].peek().run_id.unwrap();
    let served = recorded(&h, 1).await;
    assert_eq!((served.error_count, served.rejected_count), (0, 0));

    h.supervisors[0].disable().await;
    for _ in 0..3 {
        assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    }
    let after = recorded(&h, 4).await;
    assert_eq!(after.request_count, 4);
    assert_eq!((after.error_count, after.rejected_count), (3, 3));
    assert_eq!(after.avg_duration_ms, served.avg_duration_ms);
    assert_eq!(after.effective_tps, served.effective_tps);

    // What the error-rate watchdog of that run would see.
    let id = service_id(&h).await;
    assert_eq!(
        h.state
            .db
            .error_rate_since(id, run_id, 0, 400)
            .await
            .unwrap(),
        (1, 0)
    );
    let (_, metrics) = send(management::router(h.state.clone()), "GET", "/metrics", "").await;
    assert!(
        metrics.contains("ananke_requests_total{service=\"demo\"} 1\n"),
        "only the request that was proxied: {metrics}"
    );
    h.cleanup().await;
}

/// An alias is a name for a service, and has no history of its own.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rejection_by_alias_counts_for_the_service() {
    let mut demo = minimal_llama_service("demo", 0);
    demo.aliases = vec![AliasConfig {
        name: "agent".into(),
        set_params: Default::default(),
        listed: true,
    }];
    let h = build_harness(vec![demo]).await;
    h.supervisors[0].disable().await;
    let (status, body) = chat_as(&h, "agent").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("service_disabled") && body.contains("`agent`"));

    let bucket = recorded(&h, 1).await;
    assert_eq!(bucket.service.as_deref(), Some("demo"));
    assert_eq!((bucket.error_count, bucket.rejected_count), (1, 1));
    assert_eq!(h.state.db.resolve_service_id("agent").await.unwrap(), None);
    h.cleanup().await;
}

/// A reload has added the service, but the reconciler has not set it up yet, so
/// neither its supervisor nor its row in the database exists.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_is_not_ready_yet_counts_its_rejections() {
    let h = build_harness(vec![minimal_llama_service("other", 0)]).await;
    let mut services = h.state.config.effective().services.clone();
    services.push(minimal_llama_service("demo", 0));
    h.state.config.swap_effective_for_test(EffectiveConfig {
        daemon: h.state.config.effective().daemon.clone(),
        services: services.clone(),
    });
    assert_eq!(
        h.state.db.resolve_service_id("demo").await.unwrap(),
        None,
        "the premise of this test"
    );
    let (status, body) = chat_as(&h, "demo").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("service_not_ready"), "{body}");
    let id = service_id(&h).await;
    let bucket = recorded_for(&h, id, 1).await;
    assert_eq!((bucket.error_count, bucket.rejected_count), (1, 1));

    // The service takes over the row, and with it the count.
    common::reload(&h, services, &["demo"]);
    wait_until("demo to be provisioned", || {
        h.state.registry.get("demo").is_some()
    })
    .await;
    assert_eq!(service_id(&h).await, id);
    h.state.registry.get("demo").unwrap().shutdown().await;
    h.cleanup().await;
}

/// A request can still be waiting for a service when a reload renames it. The
/// next boot takes a rename whose old name is in use for one that it has yet to
/// apply, and could disable the service again.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rejection_does_not_bring_a_retired_name_back() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let rename = Rename {
        old_name: "demo",
        new_name: "renamed",
        old_name_in_use: false,
    };
    let db = &h.state.db;
    db.apply_renames(&[rename], History::Stays, 5)
        .await
        .unwrap();
    h.supervisors[0].disable().await;
    assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    recorded(&h, 1).await;
    let rows = db.list_services_for_retention().await.unwrap();
    let demo = rows.iter().find(|s| s.name == "demo").unwrap();
    assert_eq!(demo.deleted_at, Some(5));
    h.cleanup().await;
}

/// Whatever the query asks for, it must end. A bucket that did not fit an i64
/// became negative, and the daemon stepped backwards through time for ever,
/// with the database locked.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_query_without_bounds_is_answered_or_refused() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    h.supervisors[0].disable().await;
    assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    recorded(&h, 1).await;
    let query = async |query: &str| {
        let app = management::router(h.state.clone());
        let (status, body) = send(app, "GET", &format!("/api/metrics?{query}"), "").await;
        let count = serde_json::from_str::<MetricsResponse>(&body)
            .map(|r| r.buckets.iter().map(|b| b.request_count).sum::<i64>());
        (status, count.ok())
    };

    for refused in [
        "bucket=18446744073709551615ms",
        "bucket=9223372036854775808ms",
        "bucket=18446744073709551615s",
        "bucket=5124095576030431h",
        "bucket=-1ms",
        // More buckets than anyone can use, over all that is kept.
        "bucket=1ms&since=0",
        "bucket=1s&since=-9223372036854775808&until=9223372036854775807",
    ] {
        assert_eq!(
            query(refused).await,
            (StatusCode::BAD_REQUEST, None),
            "{refused}"
        );
    }
    for (answered, count) in [
        ("bucket=9223372036854775807ms", 1),
        ("bucket=0ms", 1),
        ("bucket=1m&since=0", 1),
        (
            "bucket=1m&since=-9223372036854775808&until=9223372036854775807",
            1,
        ),
        (
            "bucket=1s&since=9223372036854775807&until=-9223372036854775808",
            0,
        ),
    ] {
        assert_eq!(
            query(answered).await,
            (StatusCode::OK, Some(count)),
            "{answered}"
        );
    }
    h.cleanup().await;
}

/// Seeding the "last used" time at boot must not turn a client that keeps
/// retrying against a disabled service into use of it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_service_that_only_rejected_was_never_used() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    h.supervisors[0].disable().await;
    assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    recorded(&h, 1).await;
    assert!(
        h.state
            .db
            .load_last_request_times()
            .await
            .unwrap()
            .is_empty()
    );
    h.cleanup().await;
}

/// A harness whose `demo` listens on a port of its own, and that port.
async fn harness_with_proxy() -> (TestHarness, u16) {
    let port = free_port();
    let h = build_harness(vec![minimal_llama_service("other", 0)]).await;
    let mut services = h.state.config.effective().services.clone();
    let mut demo = minimal_llama_service("demo", port);
    demo.private_port = h.echo_port;
    services.push(demo);
    common::reload(&h, services, &["demo"]);
    wait_until("demo to be provisioned", || {
        h.state.registry.get("demo").is_some()
    })
    .await;
    wait_until("the listener", || {
        std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
    })
    .await;
    (h, port)
}

/// What a process writes is for the operator. It can hold a secret, or the
/// prompt of someone else, so a client only learns how the process ended.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_is_not_told_what_the_process_wrote() {
    const SECRET: &str = "prompt was: my password is hunter2";
    let (h, port) = harness_with_proxy().await;
    let demo = h.state.registry.get("demo").unwrap();
    h.echo_state.unhealthy.store(true, Ordering::Relaxed);
    h.process_spawner.set_last_words(SECRET);

    for surface in ["openai", "proxy"] {
        wait_until("the backoff to end", || {
            demo.peek_state() == ServiceState::Idle
        })
        .await;
        let app = openai::router(h.state.clone());
        let answer = tokio::spawn(async move {
            let body = r#"{"model":"demo","messages":[]}"#;
            if surface == "openai" {
                return send(app, "POST", "/v1/chat/completions", body).await.1;
            }
            let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
            let request = reqwest::Client::new().post(url).body(body);
            request.send().await.unwrap().text().await.unwrap()
        });
        wait_until("the child", || demo.peek().pid.is_some()).await;
        assert!(h.process_spawner.exit(demo.peek().pid.unwrap() as u32, 7));
        let body = answer.await.unwrap();
        assert!(body.contains("the process exited with code 7"), "{body}");
        assert!(!body.contains("hunter2"), "{surface}: {body}");
    }

    let failures = h
        .state
        .db
        .recent_service_failures(service_id(&h).await, 10)
        .await
        .unwrap();
    assert_eq!(failures.len(), 2);
    assert!(
        failures.iter().all(|f| f.message.ends_with(SECRET)),
        "{failures:?}"
    );
    demo.shutdown().await;
    h.cleanup().await;
}

/// The service's own port records the same endpoints whether it answers or not.
#[tokio::test(flavor = "multi_thread")]
async fn the_per_service_proxy_records_its_rejections() {
    let (h, port) = harness_with_proxy().await;
    h.state.registry.get("demo").unwrap().disable().await;

    let client = reqwest::Client::new();
    for path in ["/health", "/v1/chat/completions", "/v1/completions"] {
        let response = client
            .post(format!("http://127.0.0.1:{port}{path}"))
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 503, "{path}");
    }
    let bucket = recorded(&h, 2).await;
    assert_eq!((bucket.request_count, bucket.rejected_count), (2, 2));

    let handle = h.state.registry.get("demo").unwrap();
    handle.shutdown().await;
    h.cleanup().await;
}

/// The service stops between the moment that a request is let through and the
/// moment that it is forwarded, so there is no child to forward it to.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_request_that_finds_no_child_is_recorded_too() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    let (stub, mut commands) = SupervisorHandle::stub_with_mailbox();
    h.state.registry.insert("demo".into(), stub.into());
    tokio::spawn(async move {
        while let Some(command) = commands.recv().await {
            if let SupervisorCommand::Ensure { ack, .. } = command {
                let _ = ack.send(EnsureResponse::AlreadyRunning);
            }
        }
    });
    assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    let bucket = recorded(&h, 1).await;
    assert_eq!((bucket.error_count, bucket.rejected_count), (1, 1));
    assert!(h.echo_state.requests.lock().is_empty());
    h.cleanup().await;
}

/// The service is running, but its child drops the connection.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_unreachable_upstream_is_recorded_too() {
    let h = build_harness(vec![minimal_llama_service("demo", 0)]).await;
    assert_eq!(chat(&h).await, StatusCode::OK);
    recorded(&h, 1).await;
    h.echo_state.drop_connections.store(true, Ordering::Relaxed);
    assert_eq!(chat(&h).await, StatusCode::SERVICE_UNAVAILABLE);
    let bucket = recorded(&h, 2).await;
    assert_eq!((bucket.error_count, bucket.rejected_count), (1, 1));
    h.cleanup().await;
}
