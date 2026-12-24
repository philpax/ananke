//! Handlers for /v1/models and the three POST body-rewriting endpoints.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::{
    num::NonZeroU32,
    task::Poll,
    time::{Duration, Instant},
};

use ananke_api::{
    openai::{
        ChatCompletionEnvelope, CompletionEnvelope, EmbeddingEnvelope, ModelListing, ModelsResponse,
    },
    shared::errors::ApiError,
};
use ananke_errors::ExpectedError;
use ananke_proxy::{InflightGuard, errors::Subject};
use ananke_tracking::progress::ProgressCell;
use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{Router, get, post},
};
use bytes::Bytes;
use futures::TryStreamExt;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Frame, SizeHint};
use serde_json::Value;
use tracing::{info, warn};

use crate::{
    api::openai::{
        errors, filters,
        metrics::{MetricsBody, MetricsRecorder, RequestMetricsRecorder},
        route::{self, Route, Unroutable},
        stall::{self, StallDisarm},
        stream_options,
    },
    config::{ModelTarget, ServiceConfig},
    daemon::app_state::AppState,
    supervise::{
        EnsureOutcome, await_ensure, provision::ensure_failure_to_api_code, state::ServiceState,
    },
};

pin_project_lite::pin_project! {
    /// Wraps a body and holds an [`InflightGuard`] so the counter stays elevated
    /// until the full response body (including SSE streams) has been consumed.
    /// On each forwarded data frame it stamps the per-service `progress` cell
    /// (feeding the stall watchdog's run-level liveness check) and, on the
    /// first frame, disarms this request's stall timer.
    struct GuardedBody<B> {
        #[pin]
        body: B,
        _guard: InflightGuard,
        stall: Option<StallDisarm>,
        progress: Option<ProgressCell>,
    }
}

impl<B: hyper::body::Body> hyper::body::Body for GuardedBody<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.project();
        let polled = this.body.poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &polled
            && frame.data_ref().is_some()
        {
            // Any data frame is proof the child is producing output: record
            // service-level progress, and disarm this request's stall timer.
            if let Some(progress) = this.progress.as_ref() {
                progress.record();
            }
            if let Some(stall) = this.stall.as_mut() {
                stall.disarm();
            }
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

pub fn register(router: Router, state: AppState) -> Router {
    // Build the main routes against AppState, collapse to Router<()>, then
    // merge the unimplemented stubs (which already return Router<()>) and
    // the caller's router.
    let implemented: Router = Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
        .with_state(state.clone());
    let stubs: Router = crate::api::openai::unimplemented::register(Router::new(), state);
    router.merge(implemented).merge(stubs)
}

#[utoipa::path(
    summary = "List available models (OpenAI-compatible)",get, path = "/v1/models", responses((status = 200, body = ModelsResponse)))]
pub async fn list_models(State(state): State<AppState>) -> Response {
    let mut data = Vec::new();
    let effective = state.config.effective();
    for svc in &effective.services {
        // Hide services whose template doesn't speak OpenAI. llama-cpp
        // does; `command` services don't (wrap them in a llama-cpp-
        // compatible proxy if you need to list one here).
        if !svc.openai_compat {
            continue;
        }
        let available = match state.registry.get(&svc.name) {
            Some(handle) => matches!(
                handle.peek_state(),
                ServiceState::Idle | ServiceState::Starting | ServiceState::Running
            ),
            // A reload has just added the service. Once it has a supervisor it
            // will be idle, or disabled if the operator disabled it before. An
            // idle one is listed already, so that an alias that moves to it
            // does not disappear for the time in between.
            None => !route::starts_disabled(&state.db, &svc.name).await,
        };
        if !available {
            continue;
        }
        // Routing does not read `listed`: a request that names an unlisted
        // service or alias is handled like any other.
        if svc.listed {
            data.push(model_listing(&svc.name, svc));
        }
        for alias in svc.aliases.iter().filter(|a| a.listed) {
            data.push(model_listing(&alias.name, svc));
        }
    }
    let body = ModelsResponse::new(data);
    (StatusCode::OK, Json(body)).into_response()
}

/// The listing entry that offers `svc` as `id`, its own name or an alias.
fn model_listing(id: &str, svc: &ServiceConfig) -> ModelListing {
    let limits = svc.context_limits();
    ModelListing {
        max_input_tokens: limits.max_input_tokens.map(NonZeroU32::get),
        max_tokens: limits.max_tokens.map(NonZeroU32::get),
        ..ModelListing::new(id.to_string(), svc.modality, svc.metadata.clone())
    }
}

#[utoipa::path(
    summary = "Chat completion (OpenAI-compatible proxy)",
    post,
    path = "/v1/chat/completions",
    request_body = ChatCompletionEnvelope,
    responses(
        (status = 200, description = "Proxied from upstream"),
        (status = 400, body = ApiError, description = "invalid_request_error"),
        (status = 404, body = ApiError, description = "model_not_found"),
        (status = 503, body = ApiError, description = "service_disabled, service_not_ready, start_queue_full, start_failed, insufficient_capacity, service_blocked"),
        (status = 502, body = ApiError, description = "upstream_unavailable")
    )
)]
pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    forward_json_post("/v1/chat/completions", state, headers, body).await
}

#[utoipa::path(
    summary = "Text completion (OpenAI-compatible proxy)",
    post,
    path = "/v1/completions",
    request_body = CompletionEnvelope,
    responses(
        (status = 200, description = "Proxied from upstream"),
        (status = 400, body = ApiError, description = "invalid_request_error"),
        (status = 404, body = ApiError, description = "model_not_found"),
        (status = 503, body = ApiError, description = "service_disabled, service_not_ready, start_queue_full, start_failed, insufficient_capacity, service_blocked"),
        (status = 502, body = ApiError, description = "upstream_unavailable")
    )
)]
pub async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    forward_json_post("/v1/completions", state, headers, body).await
}

#[utoipa::path(
    summary = "Embeddings (OpenAI-compatible proxy)",
    post,
    path = "/v1/embeddings",
    request_body = EmbeddingEnvelope,
    responses(
        (status = 200, description = "Proxied from upstream"),
        (status = 400, body = ApiError, description = "invalid_request_error"),
        (status = 404, body = ApiError, description = "model_not_found"),
        (status = 503, body = ApiError, description = "service_disabled, service_not_ready, start_queue_full, start_failed, insufficient_capacity, service_blocked"),
        (status = 502, body = ApiError, description = "upstream_unavailable")
    )
)]
pub async fn embeddings(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    forward_json_post("/v1/embeddings", state, headers, body).await
}

async fn forward_json_post(
    path: &'static str,
    state: AppState,
    headers: HeaderMap,
    body_bytes: Bytes,
) -> Response {
    let request_start = Instant::now();
    // Untyped on purpose: the body belongs to the client and is forwarded
    // verbatim. Besides the operator's `set_params`, the daemon reads `model`,
    // `stream`, and `stream_options`, and writes back at most `model`,
    // `timings_per_token`, and `stream_options.include_usage`; every other
    // key has to survive the round trip unexamined, which a struct would not
    // let it do.
    let mut parsed: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            warn!(endpoint = path, error = %e, "request rejected: invalid JSON body");
            return errors::bad_request(format!("invalid JSON body: {e}"));
        }
    };
    let model = match parsed.get("model").and_then(|v| v.as_str()) {
        Some(m) => m.to_string(),
        None => {
            warn!(endpoint = path, "request rejected: missing `model` field");
            return errors::bad_request("request body missing `model` field");
        }
    };

    info!(model = %model, endpoint = path, "openai request received");

    // From here on, `model` is the name the client used, which errors and
    // metrics report, and `svc.name` is the service behind it.
    let eff = state.config.effective();
    let Route { target, handle } = match route::resolve(&eff, &state, path, &model).await {
        Ok(route) => route,
        Err(Unroutable { error, service }) => {
            let response = error.into_response();
            if let Some(svc) = service {
                record_rejection(&state, svc, &model, path, request_start, response.status()).await;
            }
            return response;
        }
    };
    let ModelTarget {
        service: svc,
        alias,
    } = target;
    if alias.is_some() {
        info!(model = %model, service = %svc.name, endpoint = path, "request names an alias");
        // The filters and the upstream see the name they would see if the
        // client had named the service.
        parsed["model"] = Value::String(svc.name.to_string());
    }

    // Ensure the service is running (coalescing concurrent first-requests).
    let max_request_duration = Duration::from_millis(svc.max_request_duration_ms);
    if let EnsureOutcome::Failed(failure) = await_ensure(&handle, max_request_duration).await {
        let error = ensure_failure_to_api_code(Subject::Model(model.as_str().into()), failure);
        let response = route::rejected(path, &model, &svc.name, error).into_response();
        record_rejection(&state, svc, &model, path, request_start, response.status()).await;
        return response;
    }

    // Apply filters, then the alias's fields, so that an alias can override a
    // filter that applies to the whole service.
    filters::apply(&mut parsed, &svc.filters);
    if let Some(alias) = alias {
        filters::set_params(&mut parsed, &alias.set_params);
    }
    // For openai-proxy command services, rewrite the JSON `model` field
    // to the upstream's expected name. Runs after filters so the proxy
    // rewrite is the last word — operators can use filters to mangle
    // other JSON keys, but `model` is whatever `openai_proxy.upstream_model`
    // says.
    if let Some(cmd) = svc.command()
        && let Some(proxy) = &cmd.openai_proxy
    {
        parsed["model"] = Value::String(proxy.upstream_model.to_string());
    }
    // Read after the filters and the alias, which can set or strip `stream`.
    let is_streaming = parsed
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    // Also after both, so that a value the operator sets there counts as a
    // choice.
    if is_streaming && stream_options::wanted(path, &svc.filters) {
        stream_options::request_usage(&mut parsed);
    }
    // For spec-decoding llama-cpp services, ask llama.cpp to attach its
    // cumulative `timings` (including the draft counts) to every streamed
    // chunk instead of only the final one. An aborted stream never receives
    // the final chunk, and a garbage-generation wedge produces exactly that
    // traffic — long generations cut off by client timeouts — so without
    // per-chunk timings the spec-collapse watchdog gets no evidence from
    // the requests that matter most. An explicit client value wins.
    if is_streaming
        && svc.llama_cpp().is_some_and(|lc| lc.spec_type.is_some())
        && let Some(obj) = parsed.as_object_mut()
    {
        obj.entry("timings_per_token").or_insert(Value::Bool(true));
    }
    let new_body = match serde_json::to_vec(&parsed) {
        Ok(b) => b,
        Err(e) => return errors::bad_request(format!("re-serialise failed: {e}")),
    };

    // Bump activity and acquire an in-flight guard before forwarding.
    state.activity.ping(&svc.name);
    let counter = state.inflight.counter(&svc.name);
    let guard = InflightGuard::new(counter);
    let Some(port) = state.config.child_port(&svc.name) else {
        warn!(model = %model, service = %svc.name, "the service stopped before the request reached it");
        let response = errors::start_failed(&model, "upstream unavailable");
        record_rejection(&state, svc, &model, path, request_start, response.status()).await;
        return response;
    };

    // Per-service last-frame stamp for the stall watchdog. Present whenever the
    // watchdog is enabled; every forwarded frame (streaming or not) bumps it,
    // so a stalled request can tell "the whole service is silent" (wedge) from
    // "another request is streaming fine" (just queued).
    let progress = svc
        .auto_restart
        .ttft_stall
        .map(|_| state.progress.stamp(&svc.name));

    // Arm the stall watchdog only for streaming requests. A streaming upstream
    // returns headers before any token, so silence on the body is the wedge
    // signal. Non-streaming responses only arrive once fully buffered, making
    // TTFT indistinguishable from a slow-but-healthy generation — those are
    // bounded by `max_request_duration`, not this watchdog. Armed before the
    // request is sent so it also covers a child that never returns headers.
    let mut stall = match (
        svc.auto_restart.ttft_stall,
        is_streaming,
        handle.peek().run_id,
    ) {
        (Some(trigger), true, Some(run_id)) => progress.clone().map(|prog| {
            stall::arm(
                handle.clone(),
                run_id,
                Duration::from_millis(trigger.timeout_ms),
                prog,
            )
        }),
        _ => None,
    };

    // Build hyper client and forward to the upstream service.
    let client = hyper_util::client::legacy::Client::builder(hyper_util::rt::TokioExecutor::new())
        .build_http::<http_body_util::combinators::BoxBody<
        Bytes,
        Box<dyn std::error::Error + Send + Sync>,
    >>();

    // Invariant: the port is a validated `u16` and `path` is a static route
    // string, so the constructed http URL always parses.
    let uri = format!("http://127.0.0.1:{port}{path}")
        .parse::<hyper::Uri>()
        .unwrap_or_else(|_| unreachable!("uri from a validated port and static route path parses"));
    let mut req = hyper::Request::builder().method("POST").uri(uri);
    for (k, v) in headers.iter() {
        if k == hyper::header::HOST || k == hyper::header::CONTENT_LENGTH {
            continue;
        }
        req = req.header(k, v);
    }
    req = req.header(hyper::header::CONTENT_TYPE, "application/json");
    req = req.header(hyper::header::CONTENT_LENGTH, new_body.len());
    let upstream_body = http_body_util::Full::new(Bytes::from(new_body))
        .map_err(|never| match never {})
        .boxed();
    let req = match req.body(upstream_body) {
        Ok(r) => r,
        Err(e) => {
            // Never left the ground — disarm so the timer doesn't fire against
            // a healthy run five minutes from now.
            if let Some(s) = stall.as_mut() {
                s.disarm();
            }
            return errors::bad_request(format!("build request: {e}"));
        }
    };

    let resp = match client.request(req).await {
        Ok(r) => r,
        Err(e) => {
            // A synchronous upstream failure (e.g. connection reset during a
            // drain race) is not a stall — disarm before returning.
            if let Some(s) = stall.as_mut() {
                s.disarm();
            }
            warn!(error = %e, model = %model, service = %svc.name, "upstream request failed");
            let response = errors::start_failed(&model, "upstream unavailable");
            record_rejection(&state, svc, &model, path, request_start, response.status()).await;
            return response;
        }
    };

    let (parts, upstream_body) = resp.into_parts();
    let status_code = parts.status.as_u16();
    // Convert the upstream body into a stream of data frames for axum to proxy.
    // Wrap in GuardedBody so the in-flight counter stays elevated for the full
    // duration of the response, including SSE streams. Then wrap in MetricsBody
    // to extract usage/TTFT and record per-request metrics on stream completion.
    let stream = upstream_body.into_data_stream().map_ok(Frame::data);
    let boxed: http_body_util::combinators::BoxBody<
        Bytes,
        Box<dyn std::error::Error + Send + Sync>,
    > = BodyExt::map_err(
        StreamBody::new(stream),
        |e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) },
    )
    .boxed();
    let guarded = GuardedBody {
        body: boxed,
        _guard: guard,
        stall,
        progress,
    };

    // Resolve the service_id and run_id for metric recording. If the
    // service can't be resolved (not yet in the DB), skip metrics —
    // the proxy still works, we just don't record this request.
    let service_id = state.db.resolve_service_id(&svc.name).await.ok().flatten();
    let run_id = handle.peek().run_id;

    let axum_body = if let Some(service_id) = service_id {
        let recorder = MetricsRecorder::new(
            request_start,
            service_id,
            run_id,
            model.clone(),
            path,
            is_streaming,
        );
        let metrics_body = MetricsBody::new(
            guarded,
            Box::new(RequestMetricsRecorder {
                recorder,
                db: state.db.clone(),
            }),
            status_code,
        );
        Body::new(metrics_body)
    } else {
        Body::new(guarded)
    };

    let mut out = Response::from_parts(parts, axum_body);
    // Strip hop-by-hop headers. These are per-connection directives
    // between the proxy and its upstream (llama.cpp); forwarding them
    // to the browser is incorrect and can cause the browser to close
    // the connection prematurely (e.g. llama.cpp sends
    // `keep-alive: timeout=5`, which the browser interprets as a
    // 5-second inactivity deadline — cutting off slow streaming
    // responses like image inference that takes >5s to first token).
    out.headers_mut().remove(hyper::header::CONNECTION);
    out.headers_mut().remove("transfer-encoding");
    out.headers_mut().remove("keep-alive");
    out
}

/// Record a request that `svc` never answered, whether `model` is its name or
/// an alias.
async fn record_rejection(
    state: &AppState,
    svc: &ServiceConfig,
    model: &str,
    endpoint: &'static str,
    request_start: Instant,
    status: StatusCode,
) {
    match rejected_service_id(state, &svc.name).await {
        Ok(id) => MetricsRecorder::new(request_start, id, None, model.into(), endpoint, false)
            .reject(state.db.clone(), status.as_u16()),
        Err(e) => warn!(service = %svc.name, error = %e, "failed to count a rejected request"),
    }
}

/// The row to count a rejection under. A service that a reload is still setting
/// up can have none, so it gets one here. A row that exists stays as it is: a
/// rename may have retired it, and must not find it in use again.
async fn rejected_service_id(state: &AppState, service: &str) -> Result<i64, ExpectedError> {
    match state.db.resolve_service_id(service).await? {
        Some(id) => Ok(id),
        None => {
            let now = ananke_time::now_unix_ms();
            state.db.upsert_service(service, now).await
        }
    }
}
