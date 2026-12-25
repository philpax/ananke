#![cfg(feature = "test-fakes")]
mod common;

use ananke::api::openai;
use ananke_api::openai::ModelsResponse;
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{TestHarness, build_harness, minimal_llama_service};
use tower::util::ServiceExt;

#[tokio::test(flavor = "current_thread")]
async fn get_v1_models_lists_registered_services() {
    let h = build_harness(vec![
        minimal_llama_service("alpha", 0),
        minimal_llama_service("beta", 0),
    ])
    .await;
    let app = openai::router(h.state.clone());
    let req = axum::http::Request::builder()
        .method("GET")
        .uri("/v1/models")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let names: Vec<String> = parsed["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&"alpha".to_string()));
    assert!(names.contains(&"beta".to_string()));
    h.cleanup().await;
}

/// `listed = false` hides a service from the listing and changes nothing about
/// how a request that names it is handled, errors included.
#[tokio::test(flavor = "current_thread")]
async fn an_unlisted_service_is_routed_but_not_listed() {
    let mut hidden = minimal_llama_service("hidden", 0);
    hidden.listed = false;
    let h = build_harness(vec![minimal_llama_service("alpha", 0), hidden]).await;
    assert_eq!(listed_models(&h).await, ["alpha"]);

    for path in ["/v1/chat/completions", "/v1/completions"] {
        assert_eq!(post_hidden(&h, path).await, StatusCode::OK, "{path}");
    }
    let sunk = h.echo_state.sink.lock().clone();
    assert_eq!(sunk.len(), 2);
    assert!(sunk.iter().all(|body| body["model"] == "hidden"));
    assert_eq!(listed_models(&h).await, ["alpha"], "running and unlisted");

    let hidden = h.state.registry.get("hidden").unwrap();
    hidden.disable().await;
    assert_eq!(
        post_hidden(&h, "/v1/chat/completions").await,
        StatusCode::SERVICE_UNAVAILABLE,
        "a disabled unlisted service is not reported as unknown"
    );
    h.cleanup().await;
}

async fn listed_models(h: &TestHarness) -> Vec<String> {
    let req = Request::builder()
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    let resp = openai::router(h.state.clone()).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let models: ModelsResponse = serde_json::from_slice(&bytes).unwrap();
    models.data.into_iter().map(|m| m.id).collect()
}

async fn post_hidden(h: &TestHarness, path: &str) -> StatusCode {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(r#"{"model":"hidden"}"#))
        .unwrap();
    let resp = openai::router(h.state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    status
}
