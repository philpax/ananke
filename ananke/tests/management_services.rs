//! Integration tests for the management API's service endpoints.
#![cfg(feature = "test-fakes")]

mod common;

use std::num::NonZeroU32;

use ananke::config::{AliasConfig, SplitMode};
use ananke_config::validate::{
    ContextLimits, OpenAiProxyConfig, TemplateConfig,
    test_fixtures::{expect_command, minimal_command_service},
};
use axum::{body::to_bytes, http::StatusCode};
use common::{build_harness, minimal_llama_service};
use serde_json::json;
use tower::util::ServiceExt;

#[tokio::test(flavor = "current_thread")]
async fn api_services_lists_registered() {
    let h = build_harness(vec![
        minimal_llama_service("alpha", 0),
        minimal_llama_service("beta", 0),
    ])
    .await;
    let app = ananke::api::management::router(h.state.clone());
    let req = axum::http::Request::builder()
        .method("GET")
        .uri("/api/services")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert!(parsed["services"].is_array());
    let names: Vec<String> = parsed["services"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&"alpha".to_string()));
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn api_service_detail_by_name() {
    let h = build_harness(vec![minimal_llama_service("alpha", 12345)]).await;
    let app = ananke::api::management::router(h.state.clone());
    let req = axum::http::Request::builder()
        .method("GET")
        .uri("/api/services/alpha")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["name"], "alpha");
    assert_eq!(parsed["port"], 12345);
    h.cleanup().await;
}

async fn get_json(h: &common::TestHarness, uri: &str) -> serde_json::Value {
    let app = ananke::api::management::router(h.state.clone());
    let req = axum::http::Request::builder()
        .uri(uri)
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn detail_reports_a_tensor_split_with_its_weights() {
    let mut svc = minimal_llama_service("split", 0);
    svc.gpu_allow = vec![0, 1];
    svc.split_mode = SplitMode::Tensor;
    svc.tensor_split_weights = Some(vec![1.0, 2.0]);
    let h = build_harness(vec![svc]).await;
    let detail = get_json(&h, "/api/services/split").await;
    let placement = &detail["placement"];
    assert_eq!(placement["gpu_allow"], serde_json::json!([0, 1]));
    assert_eq!(placement["split"]["mode"], "tensor");
    assert_eq!(
        placement["split"]["tensor_split_weights"],
        serde_json::json!([1.0, 2.0])
    );
    assert_eq!(placement["allocation"]["kind"], "estimated");
    assert!(detail.get("command").is_none());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_unlisted_service_is_shown_as_unlisted() {
    let mut hidden = minimal_llama_service("hidden", 0);
    hidden.listed = false;
    let h = build_harness(vec![minimal_llama_service("alpha", 0), hidden]).await;

    let list = get_json(&h, "/api/services").await;
    let listed: Vec<_> = list["services"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["name"].as_str().unwrap(), s["listed"].as_bool().unwrap()))
        .collect();
    assert_eq!(listed, [("alpha", true), ("hidden", false)]);
    let detail = get_json(&h, "/api/services/hidden").await;
    assert_eq!(detail["listed"], false);
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn detail_reports_each_declared_context_limit() {
    let mut both = minimal_command_service("both", vec!["serve".into()]);
    expect_command(&mut both).context_limits = ContextLimits {
        max_input_tokens: NonZeroU32::new(114_688),
        max_tokens: NonZeroU32::new(16_384),
    };
    let mut cap = minimal_command_service("cap", vec!["serve".into()]);
    expect_command(&mut cap).context_limits.max_tokens = NonZeroU32::new(4_096);
    let h = build_harness(vec![both, cap]).await;

    let detail = get_json(&h, "/api/services/both").await;
    assert_eq!(detail["max_input_tokens"], 114_688);
    assert_eq!(detail["max_tokens"], 16_384);
    let detail = get_json(&h, "/api/services/cap").await;
    assert!(detail.get("max_input_tokens").is_none());
    assert_eq!(detail["max_tokens"], 4_096);
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn detail_shows_a_services_aliases() {
    let mut svc = minimal_llama_service("big", 0);
    svc.aliases = vec![
        AliasConfig {
            name: "agent".into(),
            set_params: Default::default(),
            listed: true,
        },
        AliasConfig {
            name: "fast".into(),
            set_params: [("reasoning_effort".to_string(), json!("low"))].into(),
            listed: false,
        },
    ];
    let h = build_harness(vec![svc, minimal_llama_service("plain", 0)]).await;
    let detail = get_json(&h, "/api/services/big").await;
    assert_eq!(
        detail["aliases"],
        json!([
            {"name": "agent", "listed": true},
            {"name": "fast", "listed": false, "set_params": {"reasoning_effort": "low"}},
        ])
    );
    let plain = get_json(&h, "/api/services/plain").await;
    assert!(plain.get("aliases").is_none());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn openai_compat_and_command_settings_reach_the_wire() {
    let mut proxied = minimal_command_service("proxied", vec!["serve".into()]);
    proxied.openai_compat = true;
    proxied.description = Some("An image model.".into());
    if let TemplateConfig::Command(cmd) = &mut proxied.template_config {
        cmd.openai_proxy = Some(OpenAiProxyConfig {
            upstream_model: "upstream-name".into(),
        });
    }
    let plain = minimal_command_service("plain", vec!["serve".into()]);
    let h = build_harness(vec![proxied, plain]).await;

    let list = get_json(&h, "/api/services").await;
    let row = |name: &str| {
        list["services"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["name"] == name)
            .unwrap()
            .clone()
    };
    assert_eq!(row("proxied")["openai_compat"], true);
    assert_eq!(row("proxied")["description"], "An image model.");
    assert_eq!(row("plain")["openai_compat"], false);
    assert!(row("plain").get("description").is_none());

    let detail = get_json(&h, "/api/services/proxied").await;
    assert_eq!(detail["command"]["upstream_model"], "upstream-name");
    assert_eq!(detail["command"]["private_port_fixed"], false);
    assert!(detail["placement"].get("split").is_none());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn groups_reach_the_service_list_and_detail_but_not_the_openai_listing() {
    let mut grouped = minimal_llama_service("grouped", 0);
    grouped.group = Some("Qwen4 35B/Long context".into());
    let h = build_harness(vec![grouped, minimal_llama_service("loose", 0)]).await;

    let list = get_json(&h, "/api/services").await;
    let services = list["services"].as_array().unwrap();
    assert_eq!(services[0]["group"], "Qwen4 35B/Long context");
    assert!(services[1].get("group").is_none());

    let detail = get_json(&h, "/api/services/grouped").await;
    assert_eq!(detail["group"], "Qwen4 35B/Long context");
    let detail = get_json(&h, "/api/services/loose").await;
    assert!(detail.get("group").is_none());

    let openai = ananke::api::openai::router(h.state.clone());
    let req = axum::http::Request::builder()
        .uri("/v1/models")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = openai.oneshot(req).await.unwrap();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let listing = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(listing.contains("grouped"));
    assert!(!listing.contains("Long context"));
    h.cleanup().await;
}
