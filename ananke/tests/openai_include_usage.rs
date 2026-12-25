//! The OpenAI listener asks for the usage chunk of a stream on behalf of
//! clients that did not choose, so that the request's tokens are recorded.
#![cfg(feature = "test-fakes")]
mod common;

use std::{sync::atomic::Ordering, time::Duration};

use ananke::{api::openai, config::ServiceConfig};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{
    TestHarness, build_harness,
    echo_server::{USAGE_STREAM_DONE, USAGE_STREAM_TEXT, USAGE_STREAM_USAGE},
    minimal_llama_service,
};
use serde_json::{Value, json};
use tower::util::ServiceExt;

/// POST `body` to the OpenAI listener and return the response text.
async fn post(h: &TestHarness, path: &str, body: &Value) -> String {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = openai::router(h.state.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// The body the upstream receives when `body` is posted to `path`.
async fn forwarded(service: ServiceConfig, path: &str, body: Value) -> Value {
    let h = build_harness(vec![service]).await;
    post(&h, path, &body).await;
    let sunk = h.echo_state.sink.lock().clone();
    h.cleanup().await;
    assert_eq!(sunk.len(), 1);
    sunk[0].clone()
}

#[tokio::test(flavor = "current_thread")]
async fn streaming_completions_ask_for_usage() {
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let sent = forwarded(
            minimal_llama_service("alpha", 0),
            path,
            json!({"model": "alpha", "stream": true, "stream_options": {"other": 1}}),
        )
        .await;
        assert_eq!(
            sent["stream_options"],
            json!({"other": 1, "include_usage": true}),
            "{path}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn an_explicit_false_is_forwarded() {
    let body = json!({
        "model": "alpha",
        "stream": true,
        "stream_options": {"include_usage": false},
    });
    let sent = forwarded(
        minimal_llama_service("alpha", 0),
        "/v1/chat/completions",
        body.clone(),
    )
    .await;
    assert_eq!(sent, body);
}

/// OpenAI rejects `stream_options` on a request that does not stream, and
/// embeddings never do.
#[tokio::test(flavor = "current_thread")]
async fn other_requests_are_not_changed() {
    for (path, body) in [
        ("/v1/chat/completions", json!({"model": "alpha"})),
        (
            "/v1/completions",
            json!({"model": "alpha", "stream": false}),
        ),
        ("/v1/embeddings", json!({"model": "alpha", "stream": true})),
    ] {
        let sent = forwarded(minimal_llama_service("alpha", 0), path, body.clone()).await;
        assert_eq!(sent, body, "{path}");
    }
}

/// An operator strips the field for an upstream that rejects it, so it must be
/// gone whatever the client sent.
#[tokio::test(flavor = "current_thread")]
async fn strip_params_opts_a_service_out() {
    let mut service = minimal_llama_service("alpha", 0);
    service.filters.strip_params = vec!["stream_options".into()];
    let bare = json!({"model": "alpha", "stream": true});
    for path in ["/v1/chat/completions", "/v1/completions"] {
        for choice in [None, Some(false), Some(true)] {
            let mut body = bare.clone();
            if let Some(include_usage) = choice {
                body["stream_options"] = json!({"include_usage": include_usage});
            }
            let sent = forwarded(service.clone(), path, body).await;
            assert_eq!(sent, bare, "{path}: client sent {choice:?}");
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn set_params_can_opt_a_service_out() {
    let mut service = minimal_llama_service("alpha", 0);
    service
        .filters
        .set_params
        .insert("stream_options".into(), json!({"include_usage": false}));
    let sent = forwarded(
        service,
        "/v1/chat/completions",
        json!({"model": "alpha", "stream": true}),
    )
    .await;
    assert_eq!(sent["stream_options"], json!({"include_usage": false}));
}

#[tokio::test(flavor = "current_thread")]
async fn tokens_are_recorded_for_a_client_that_did_not_ask() {
    let h = build_harness(vec![minimal_llama_service("alpha", 0)]).await;
    h.echo_state.usage_stream.store(true, Ordering::Relaxed);

    let text = post(
        &h,
        "/v1/chat/completions",
        &json!({"model": "alpha", "stream": true}),
    )
    .await;
    assert_eq!(
        text,
        format!("{USAGE_STREAM_TEXT}{USAGE_STREAM_USAGE}{USAGE_STREAM_DONE}"),
        "the usage chunk reaches the client unmodified"
    );

    // The row is written by a spawned task after the body ends.
    let mut buckets = Vec::new();
    for _ in 0..50 {
        let until = ananke_time::now_unix_ms() + 60_000;
        buckets = h
            .state
            .db
            .query_request_metrics(None, 0, until, until)
            .await
            .unwrap();
        if !buckets.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(buckets.len(), 1);
    assert_eq!(buckets[0].prompt_tokens, 11);
    assert_eq!(buckets[0].completion_tokens, 7);

    h.cleanup().await;
}
