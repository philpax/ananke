//! `[[service.alias]]` names on the OpenAI listener: routing, the request body
//! each one produces, the listing, and config reloads.
#![cfg(feature = "test-fakes")]
mod common;

use std::{num::NonZeroU32, time::Duration};

use ananke::{
    api::openai,
    config::{AliasConfig, EffectiveConfig, ServiceConfig},
};
use ananke_api::{events::Event, shared::Modality};
use ananke_config::{
    Migration,
    validate::{
        ContextLimits, OpenAiProxyConfig,
        test_fixtures::{expect_command, minimal_command_service},
    },
};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use common::{TestHarness, build_harness, minimal_llama_service};
use serde_json::{Value, json};
use tower::util::ServiceExt;

const CHAT: &str = "/v1/chat/completions";

/// An alias that sets the fields of the JSON object `set_params`.
fn alias(name: &str, set_params: Value) -> AliasConfig {
    AliasConfig {
        name: name.into(),
        set_params: serde_json::from_value(set_params).unwrap(),
        listed: true,
    }
}

fn llama_with(name: &str, aliases: Vec<AliasConfig>) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, 0);
    svc.aliases = aliases;
    svc
}

/// A command service whose upstream knows the model as `upstream`.
fn proxied_with(name: &str, aliases: Vec<AliasConfig>) -> ServiceConfig {
    let mut svc = minimal_command_service(name, vec!["serve".into()]);
    svc.openai_compat = true;
    svc.aliases = aliases;
    expect_command(&mut svc).openai_proxy = Some(OpenAiProxyConfig {
        upstream_model: "upstream".into(),
    });
    svc
}

async fn send(h: &TestHarness, req: Request<Body>) -> (StatusCode, Value) {
    let resp = openai::router(h.state.clone()).oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

async fn post(h: &TestHarness, path: &str, body: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    send(h, req).await
}

/// The body the child receives when `body` is posted to `path`.
async fn forwarded(h: &TestHarness, path: &str, body: Value) -> Value {
    let (status, response) = post(h, path, body).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    h.echo_state.sink.lock().last().unwrap().clone()
}

async fn listing(h: &TestHarness) -> Vec<Value> {
    let req = Request::builder()
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    let (status, body) = send(h, req).await;
    assert_eq!(status, StatusCode::OK);
    body["data"].as_array().unwrap().clone()
}

async fn listed_ids(h: &TestHarness) -> Vec<String> {
    let models = listing(h).await;
    models
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect()
}

/// Replace the services, as a config reload does, without waiting for the
/// reconciler to act on the change.
fn reload(h: &TestHarness, services: Vec<ServiceConfig>) {
    let services = services
        .into_iter()
        .map(|mut svc| {
            svc.private_port = h.new_echo_port();
            svc
        })
        .collect();
    h.state.config.swap_effective_for_test(EffectiveConfig {
        daemon: h.state.config.effective().daemon.clone(),
        services,
    });
}

/// Filters run first, an alias overrides them, and the upstream's model name
/// has the last word.
#[tokio::test(flavor = "current_thread")]
async fn each_alias_produces_its_own_body() {
    let mut svc = proxied_with(
        "big",
        vec![
            alias("agent", json!({})),
            alias("fast", json!({"reasoning_effort": "low", "top_k": 1})),
        ],
    );
    svc.filters.strip_params = vec!["seed".into()];
    svc.filters.set_params = [
        ("reasoning_effort".to_string(), json!("high")),
        ("min_p".to_string(), json!(0.1)),
    ]
    .into();
    let h = build_harness(vec![svc]).await;

    for path in [CHAT, "/v1/completions", "/v1/embeddings"] {
        let body = |model: &str| json!({"model": model, "seed": 1, "top_k": 40});
        let own = forwarded(&h, path, body("big")).await;
        assert_eq!(
            own,
            json!({"model": "upstream", "top_k": 40, "reasoning_effort": "high", "min_p": 0.1})
        );
        assert_eq!(forwarded(&h, path, body("agent")).await, own);
        assert_eq!(
            forwarded(&h, path, body("fast")).await,
            json!({"model": "upstream", "top_k": 1, "reasoning_effort": "low", "min_p": 0.1})
        );
    }
    h.cleanup().await;
}

/// Without an `openai_proxy`, the child sees the name it would see if the
/// client had named the service.
#[tokio::test(flavor = "current_thread")]
async fn a_llama_service_receives_its_own_name() {
    let h = build_harness(vec![
        llama_with("big", vec![alias("agent", json!({}))]),
        minimal_llama_service("other", 0),
    ])
    .await;
    let sent = forwarded(&h, CHAT, json!({"model": "agent"})).await;
    assert_eq!(sent, json!({"model": "big"}));
    h.cleanup().await;
}

/// The usage chunk is asked for after the alias's fields are set, so an alias
/// can turn streaming on, and can decide about the chunk itself.
#[tokio::test(flavor = "current_thread")]
async fn usage_is_requested_after_the_alias_applies() {
    let h = build_harness(vec![llama_with(
        "big",
        vec![
            alias("streaming", json!({"stream": true})),
            alias(
                "uncounted",
                json!({"stream_options": {"include_usage": false}}),
            ),
        ],
    )])
    .await;
    let sent = forwarded(&h, CHAT, json!({"model": "streaming"})).await;
    assert_eq!(sent["stream_options"], json!({"include_usage": true}));
    let sent = forwarded(&h, CHAT, json!({"model": "uncounted", "stream": true})).await;
    assert_eq!(sent["stream_options"], json!({"include_usage": false}));
    h.cleanup().await;
}

/// A service that strips `stream_options` opts out for its aliases too. An
/// alias that writes the field itself keeps what it wrote.
#[tokio::test(flavor = "current_thread")]
async fn a_service_that_strips_the_usage_option_opts_out_its_aliases() {
    let options = json!({"include_obfuscation": false});
    let mut svc = llama_with(
        "big",
        vec![
            alias("agent", json!({})),
            alias("own", json!({"stream_options": options})),
        ],
    );
    svc.filters.strip_params = vec!["stream_options".into()];
    let h = build_harness(vec![svc]).await;
    let body = |model: &str| {
        json!({
            "model": model,
            "stream": true,
            "stream_options": {"include_usage": true},
        })
    };
    let sent = forwarded(&h, CHAT, body("agent")).await;
    assert!(sent.get("stream_options").is_none(), "{sent}");
    let sent = forwarded(&h, CHAT, body("own")).await;
    assert_eq!(sent["stream_options"], options);
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn requests_are_recorded_under_the_service_with_the_alias_name() {
    let h = build_harness(vec![llama_with("big", vec![alias("fast", json!({}))])]).await;
    let service_id = h.state.db.resolve_service_id("big").await.unwrap().unwrap();

    // Each row is written by a spawned task after the body ends.
    let mut recorded = Vec::new();
    for (i, model) in ["fast", "big"].into_iter().enumerate() {
        forwarded(&h, CHAT, json!({"model": model})).await;
        for _ in 0..50 {
            recorded = h
                .state
                .db
                .recorded_request_models(service_id)
                .await
                .unwrap();
            if recorded.len() > i {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    assert_eq!(recorded, ["fast", "big"]);
    assert!(h.state.activity.last_ms(&"big".into()).is_some());
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread")]
async fn errors_name_what_the_client_asked_for() {
    let h = build_harness(vec![llama_with("big", vec![alias("fast", json!({}))])]).await;
    h.state.registry.get("big").unwrap().disable().await;

    for path in [CHAT, "/tokenize"] {
        let (status, body) = post(&h, path, json!({"model": "fast"})).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}");
        assert_eq!(body["error"]["code"], "service_disabled", "{path}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("model `fast`"), "{path}: {message}");
    }
    assert!(listed_ids(&h).await.is_empty(), "as for the service itself");
    h.cleanup().await;
}

/// An alias carries everything the service's own entry does except the name,
/// and the two `listed` settings do not affect each other.
#[tokio::test(flavor = "current_thread")]
async fn aliases_are_listed_independently_of_the_service() {
    let unlisted = |name: &str| AliasConfig {
        listed: false,
        ..alias(name, json!({}))
    };
    let mut hidden = proxied_with("runtime", vec![alias("agent", json!({"top_k": 1}))]);
    hidden.listed = false;
    hidden.modality = Modality::Embedding;
    hidden.metadata = [("tier".to_string(), json!("gold"))].into();
    expect_command(&mut hidden).context_limits = ContextLimits {
        max_input_tokens: NonZeroU32::new(114_688),
        max_tokens: NonZeroU32::new(16_384),
    };
    let open = llama_with("open", vec![unlisted("quiet"), alias("loud", json!({}))]);
    let h = build_harness(vec![open, hidden]).await;

    let models = listing(&h).await;
    let ids: Vec<_> = models.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["open", "loud", "agent"]);
    assert_eq!(
        models[2],
        json!({
            "id": "agent",
            "object": "model",
            "created": 0,
            "owned_by": "ananke",
            "modality": "embedding",
            "max_input_tokens": 114_688,
            "max_tokens": 16_384,
            "ananke_metadata": {"tier": "gold"},
        })
    );
    for model in ["runtime", "quiet"] {
        let (status, _) = post(&h, CHAT, json!({"model": model})).await;
        assert_eq!(status, StatusCode::OK, "{model} is routable");
    }
    h.cleanup().await;
}

/// Aliases are read from the config in force on each request, so a reload
/// needs no restart to add, move, or remove one.
#[tokio::test(flavor = "current_thread")]
async fn a_reload_adds_moves_and_removes_an_alias() {
    let h = build_harness(vec![llama_with("a", vec![]), llama_with("b", vec![])]).await;
    let ask = || post(&h, CHAT, json!({"model": "agent"}));
    assert_eq!(ask().await.0, StatusCode::NOT_FOUND);

    let agent = || vec![alias("agent", json!({}))];
    reload(&h, vec![llama_with("a", agent()), llama_with("b", vec![])]);
    let sent = forwarded(&h, CHAT, json!({"model": "agent"})).await;
    assert_eq!(sent["model"], "a");

    reload(&h, vec![llama_with("a", vec![]), llama_with("b", agent())]);
    let sent = forwarded(&h, CHAT, json!({"model": "agent"})).await;
    assert_eq!(sent["model"], "b");

    reload(&h, vec![llama_with("a", vec![]), llama_with("b", vec![])]);
    let (status, body) = ask().await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"]["code"], "model_not_found");
    assert_eq!(listed_ids(&h).await, ["a", "b"]);
    h.cleanup().await;
}

/// A service is replaced and its name kept as an alias of the replacement. The
/// removed service stays registered until the reconciler has drained it, and
/// must not receive the request meant for the alias.
#[tokio::test(flavor = "current_thread")]
async fn a_removed_services_name_can_become_an_alias() {
    let h = build_harness(vec![llama_with("old", vec![]), llama_with("new", vec![])]).await;
    reload(&h, vec![llama_with("new", vec![alias("old", json!({}))])]);
    assert!(h.state.registry.get("old").is_some());

    let sent = forwarded(&h, CHAT, json!({"model": "old"})).await;
    assert_eq!(sent["model"], "new");
    assert_eq!(listed_ids(&h).await, ["new", "old"]);
    h.cleanup().await;
}

/// One reload replaces the service behind an alias. Until the reconciler has
/// set the new service up, the alias is known but not ready: clients are told
/// to retry rather than that the model does not exist, and it stays listed.
#[tokio::test(flavor = "current_thread")]
async fn an_alias_survives_the_replacement_of_its_service() {
    let agent = || vec![alias("agent", json!({}))];
    let h = build_harness(vec![llama_with("old", agent())]).await;
    assert_eq!(listed_ids(&h).await, ["old", "agent"]);

    reload(&h, vec![llama_with("new", agent())]);
    for (path, body) in [
        (CHAT, json!({"model": "agent"})),
        (CHAT, json!({"model": "new"})),
        ("/tokenize", json!({"model": "agent"})),
        // The sole llama-cpp service, chosen without a name.
        ("/tokenize", json!({"content": "hi"})),
    ] {
        let (status, response) = post(&h, path, body.clone()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path} {body}");
        let error = &response["error"];
        assert_eq!(error["code"], "service_not_ready", "{path} {body}");
        let name = body["model"].as_str().unwrap_or("new");
        let message = error["message"].as_str().unwrap();
        assert!(message.contains(&format!("model `{name}`")), "{message}");
    }
    assert_eq!(listed_ids(&h).await, ["new", "agent"]);
    let (status, _) = post(&h, CHAT, json!({"model": "old"})).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "a removed name is unknown");

    h.state.events.publish(Event::ConfigReloaded {
        at_ms: 0,
        changed_services: vec!["new".into(), "old".into()],
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while h.state.registry.get("new").is_none() {
        assert!(tokio::time::Instant::now() < deadline, "never provisioned");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let sent = forwarded(&h, CHAT, json!({"model": "agent"})).await;
    assert_eq!(sent["model"], "new");
    assert_eq!(listed_ids(&h).await, ["new", "agent"]);
    h.cleanup().await;
}

/// One reload renames a disabled service, keeps its old name as an alias, and
/// removes a service that is slow to stop. The new name has no supervisor until
/// that one is gone, but it will be disabled as well, so it is not offered as a
/// model that will soon be ready.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_disabled_service_stays_disabled_while_a_reload_renames_it() {
    let mut slow = minimal_llama_service("slow", 0);
    slow.stop_grace_ms = 20_000;
    let h = build_harness(vec![llama_with("old", vec![]), slow]).await;
    h.process_spawner.set_ignore_sigterm(true);
    forwarded(&h, CHAT, json!({"model": "slow"})).await;
    h.supervisors[0].disable().await;
    assert_eq!(listed_ids(&h).await, ["slow"]);

    h.state.config.requeue_renames(vec![Migration {
        old_name: "old".into(),
        new_name: "new".into(),
    }]);
    let renamed = llama_with("new", vec![alias("old", json!({}))]);
    common::reload(&h, vec![renamed], &["new", "old", "slow"]);
    let set_up = || h.state.registry.get("new").is_some();
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!set_up(), "the premise of this test");

    for drained in [false, true] {
        if drained {
            common::wait_until("the reload", set_up).await;
        }
        assert_eq!(listed_ids(&h).await, [""; 0], "drained: {drained}");
        for path in [CHAT, "/tokenize"] {
            for name in ["old", "new"] {
                let (status, body) = post(&h, path, json!({"model": name})).await;
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
                let error = &body["error"];
                assert_eq!(error["code"], "service_disabled", "drained: {drained}");
                let message = format!("model `{name}` is disabled: service disabled");
                assert_eq!(error["message"], message, "drained: {drained}");
            }
        }
    }
    h.cleanup().await;
}

/// The native endpoints use an alias to choose the service and nothing else:
/// their requests are forwarded byte for byte.
#[tokio::test(flavor = "current_thread")]
async fn native_endpoints_accept_an_alias() {
    let h = build_harness(vec![
        llama_with("big", vec![alias("fast", json!({"top_k": 1}))]),
        minimal_llama_service("other", 0),
        proxied_with("vllm", vec![alias("remote", json!({}))]),
    ])
    .await;
    let body = json!({"model": "fast", "content": "hi"});
    let (status, _) = post(&h, "/tokenize", body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let received = h.echo_state.requests.lock().last().unwrap().clone();
    assert_eq!(received.path, "/tokenize");
    assert_eq!(received.body, body.to_string());
    assert!(h.state.activity.last_ms(&"big".into()).is_some());
    assert!(h.state.activity.last_ms(&"other".into()).is_none());

    let (status, body) = post(&h, "/tokenize", json!({"model": "remote"})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains("model `remote`"), "{message}");
    h.cleanup().await;
}
