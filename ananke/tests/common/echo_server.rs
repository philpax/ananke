//! Test-harness echo server: spawn counter, /sink, and configurable /v1/* bodies.
#![cfg(feature = "test-fakes")]
// Not every integration test binary uses every symbol in this module.
#![allow(dead_code)]

use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody, combinators::BoxBody};
use hyper::{Request, Response, StatusCode, body::Frame, http::HeaderMap, service::service_fn};
use hyper_util::{
    rt::{TokioExecutor, TokioIo},
    server::conn::auto,
};
use parking_lot::Mutex;
use tokio::{net::TcpListener, sync::watch};
use tokio_stream::wrappers::ReceiverStream;

/// State shared across all connections to track spawns and collect request bodies.
#[derive(Clone, Default)]
pub struct EchoState {
    /// Counter incremented each time `serve()` is called.
    pub spawn_counter: Arc<AtomicU32>,
    /// Sink for recording request bodies from /v1/* endpoints.
    pub sink: Arc<Mutex<Vec<serde_json::Value>>>,
    /// Sink for recording every request the server receives (method,
    /// path, query, body). Lets tests assert that a proxy forwarded the
    /// request verbatim.
    pub requests: Arc<Mutex<Vec<EchoedRequest>>>,
    /// When set, `/v1/*` returns 200 headers and then a body that never
    /// yields a frame — simulating a wedged child that accepts a request but
    /// emits no token. Used to exercise the time-to-first-token stall
    /// watchdog.
    pub hang: Arc<AtomicBool>,
    /// When set, `/v1/*` answers with [`USAGE_STREAM_TEXT`], followed by
    /// [`USAGE_STREAM_USAGE`] only if the request set
    /// `stream_options.include_usage`, as an OpenAI-compatible server does.
    pub usage_stream: Arc<AtomicBool>,
    /// When set, `/metrics` serves a llama.cpp-style Prometheus body whose
    /// progress counters read `metrics_counter`. Tests drive the counter to
    /// simulate an advancing (healthy) or flat (wedged) child for the
    /// generation-stall watchdog; when unset, `/metrics` falls through to the
    /// generic "hello" response, simulating a child without `--metrics`.
    pub metrics_enabled: Arc<AtomicBool>,
    /// Value reported by both `/metrics` progress counters.
    pub metrics_counter: Arc<AtomicU64>,
    /// Drop newly accepted sockets before HTTP negotiation.
    pub drop_connections: Arc<AtomicBool>,
    /// Add hop-by-hop and end-to-end headers to generic responses.
    pub hop_headers: Arc<AtomicBool>,
    /// When set, `/health` answers 503, simulating a child that is still
    /// loading, so its supervisor stays in Starting.
    pub unhealthy: Arc<AtomicBool>,
    /// When set, `/health` accepts the request and never answers it, leaving
    /// the probe that sent it in flight.
    pub hang_health: Arc<AtomicBool>,
}

impl EchoState {
    /// How many requests for `path` have arrived, answered or not.
    pub fn requests_for(&self, path: &str) -> usize {
        self.requests
            .lock()
            .iter()
            .filter(|r| r.path == path)
            .count()
    }
}

/// The text frame of a `usage_stream` response.
pub const USAGE_STREAM_TEXT: &str =
    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}]}\n\n";
/// The usage frame of a `usage_stream` response.
pub const USAGE_STREAM_USAGE: &str =
    "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":7}}\n\n";
/// The terminator of a `usage_stream` response.
pub const USAGE_STREAM_DONE: &str = "data: [DONE]\n\n";

/// One request the echo server received, recorded for proxy assertions.
#[derive(Debug, Clone)]
pub struct EchoedRequest {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub headers: HeaderMap,
    pub body: String,
}

type EchoBody = BoxBody<Bytes, Box<dyn std::error::Error + Send + Sync>>;

/// Serves HTTP requests on an already-bound `listener` with the given `state`.
///
/// The caller binds, so the port cannot be claimed by another test binary in
/// the gap between choosing it and serving on it. Increments
/// `state.spawn_counter` on entry. On `/v1/chat/completions`,
/// `/v1/completions`, and `/v1/embeddings`, records the request body into
/// `state.sink`. `/health` and `/v1/models` responses include the
/// `x-echo-spawn-count` header. `/sse` streams 5 events 50ms apart.
/// Anything else returns "hello".
pub async fn serve(listener: TcpListener, state: EchoState, mut shutdown: watch::Receiver<bool>) {
    state.spawn_counter.fetch_add(1, Ordering::Relaxed);
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow() {
                    return;
                }
            }
            accept = listener.accept() => {
                let Ok((stream, _)) = accept else { continue; };
                if state.drop_connections.load(Ordering::Relaxed) {
                    continue;
                }
                let io = TokioIo::new(stream);
                let state = state.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req| {
                        let state = state.clone();
                        handle(req, state)
                    });
                    let _ = auto::Builder::new(TokioExecutor::new())
                        .serve_connection(io, svc)
                        .await;
                });
            }
        }
    }
}

async fn handle(
    req: Request<hyper::body::Incoming>,
    state: EchoState,
) -> Result<Response<EchoBody>, Infallible> {
    let (parts, incoming) = req.into_parts();
    let body_bytes = incoming
        .collect()
        .await
        .map(|c| c.to_bytes())
        .unwrap_or_default();
    state.requests.lock().push(EchoedRequest {
        method: parts.method.to_string(),
        path: parts.uri.path().to_string(),
        query: parts.uri.query().map(str::to_string),
        headers: parts.headers.clone(),
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    });
    let path = parts.uri.path();

    match path {
        "/health" if state.hang_health.load(Ordering::Relaxed) => std::future::pending().await,
        "/health" if state.unhealthy.load(Ordering::Relaxed) => {
            let body = Full::new(Bytes::from("{}")).map_err(|n| match n {}).boxed();
            Ok(Response::builder()
                .status(StatusCode::SERVICE_UNAVAILABLE)
                .body(body)
                .unwrap())
        }
        "/health" | "/v1/models" => {
            let body = Full::new(Bytes::from("{}")).map_err(|n| match n {}).boxed();
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header(
                    "x-echo-spawn-count",
                    state.spawn_counter.load(Ordering::Relaxed).to_string(),
                )
                .body(body)
                .unwrap())
        }

        "/sse" => {
            let (tx, rx) = tokio::sync::mpsc::channel::<
                Result<Frame<Bytes>, Box<dyn std::error::Error + Send + Sync>>,
            >(8);
            tokio::spawn(async move {
                for i in 0..5 {
                    let chunk = format!("data: {i}\n\n");
                    if tx.send(Ok(Frame::data(Bytes::from(chunk)))).await.is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            });
            let stream = ReceiverStream::new(rx);
            let body = StreamBody::new(stream).boxed();
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(body)
                .unwrap())
        }

        "/metrics" if state.metrics_enabled.load(Ordering::Relaxed) => {
            let n = state.metrics_counter.load(Ordering::Relaxed);
            let body = format!(
                "# TYPE llamacpp:prompt_tokens_total counter\n\
                 llamacpp:prompt_tokens_total {n}\n\
                 # TYPE llamacpp:tokens_predicted_total counter\n\
                 llamacpp:tokens_predicted_total {n}\n"
            );
            let body = Full::new(Bytes::from(body)).map_err(|n| match n {}).boxed();
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/plain; version=0.0.4")
                .body(body)
                .unwrap())
        }

        "/v1/chat/completions" | "/v1/completions" | "/v1/embeddings" => {
            let request = serde_json::from_slice::<serde_json::Value>(&body_bytes).ok();
            let wants_usage = request
                .as_ref()
                .is_some_and(|v| v["stream_options"]["include_usage"] == true);
            if let Some(v) = request {
                state.sink.lock().push(v);
            }
            // Wedge simulation: 200 headers, then a body that never produces a
            // frame. The proxy sees the request go in-flight and never
            // complete — exactly the stall the watchdog must catch.
            if state.hang.load(Ordering::Relaxed) {
                let body = StreamBody::new(futures::stream::pending::<
                    Result<Frame<Bytes>, Box<dyn std::error::Error + Send + Sync>>,
                >())
                .boxed();
                return Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(body)
                    .unwrap());
            }
            if state.usage_stream.load(Ordering::Relaxed) {
                let usage = if wants_usage { USAGE_STREAM_USAGE } else { "" };
                let body = Full::new(Bytes::from(format!(
                    "{USAGE_STREAM_TEXT}{usage}{USAGE_STREAM_DONE}"
                )))
                .map_err(|n| match n {})
                .boxed();
                return Ok(Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(body)
                    .unwrap());
            }
            let body = Full::new(Bytes::from(
                r#"{"id":"cmpl-echo","choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
            ))
            .map_err(|n| match n {})
            .boxed();
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "application/json")
                .body(body)
                .unwrap())
        }

        _ if state.hang.load(Ordering::Relaxed) && path == "/completion" => {
            let body = StreamBody::new(futures::stream::pending::<
                Result<Frame<Bytes>, Box<dyn std::error::Error + Send + Sync>>,
            >())
            .boxed();
            Ok(Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(body)
                .unwrap())
        }

        _ => {
            let body = Full::new(Bytes::from("hello"))
                .map_err(|n| match n {})
                .boxed();
            let mut response = Response::builder().status(StatusCode::OK);
            if state.hop_headers.load(Ordering::Relaxed) {
                response = response
                    .header("connection", "x-upstream-remove")
                    .header("keep-alive", "timeout=5")
                    .header("proxy-authenticate", "Basic realm=echo")
                    .header("x-upstream-remove", "secret")
                    .header("x-end-to-end", "preserved");
            }
            Ok(response.body(body).unwrap())
        }
    }
}
