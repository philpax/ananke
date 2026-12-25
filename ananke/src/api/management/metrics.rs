//! `GET /api/metrics`, `GET /api/restarts`, `GET /api/failures`, and
//! `GET /api/devices/samples` handlers.

use ananke_api::{
    devices::samples::{DeviceSampleResponse, DeviceSamplesResponse},
    metrics::{
        failures::{FailuresResponse, ServiceFailureEntry},
        get::{MetricBucketResponse, MetricsResponse},
        restarts::{RestartsResponse, ServiceRestartEntry},
    },
    shared::errors::ApiError,
};
use ananke_db::{MetricBucket, retention::METRICS_RETENTION};
use axum::{
    Json, Router,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
};
use serde::Deserialize;

use crate::{
    api::errors::ApiErrorCode, config::validate::parse_duration_ms, daemon::app_state::AppState,
};

#[derive(Debug, Deserialize)]
pub struct MetricsQuery {
    pub service: Option<String>,
    pub since: Option<i64>,
    pub until: Option<i64>,
    pub bucket: Option<String>,
}

#[utoipa::path(
    summary = "Get request metrics (time-bucketed)",
    get,
    path = "/api/metrics",
    params(
        ("service" = Option<String>, Query, description = "Filter to one service name"),
        ("since" = Option<i64>, Query, description = "Earliest timestamp_ms, inclusive (default: 1h ago). Metrics are kept for 7 days"),
        ("until" = Option<i64>, Query, description = "Latest timestamp_ms, inclusive (default: now)"),
        ("bucket" = Option<String>, Query, description = "Bucket size: \"1m\", \"5m\", \"1h\" (default: \"5m\"). At least 1s, and large enough for the range to fit into 11000 buckets"),
    ),
    responses((status = 200, body = MetricsResponse), (status = 400, body = ApiError, description = "invalid_request_error"), (status = 500, body = ApiError, description = "query_failed"))
)]
pub async fn get_metrics(State(state): State<AppState>, Query(q): Query<MetricsQuery>) -> Response {
    let now = ananke_time::now_unix_ms();
    // Nothing is recorded outside these bounds, so a range that goes beyond
    // them does not need the buckets for it.
    let until = q.until.unwrap_or(now).min(now);
    let since = q
        .since
        .unwrap_or(now - 3_600_000) // default: last 1h
        .max(now - METRICS_RETENTION.as_millis() as i64);

    let bucket = q.bucket.as_deref().unwrap_or("5m");
    let bucket_ms = match bucket_width_ms(bucket, since, until) {
        Ok(ms) => ms,
        Err(reason) => return ApiErrorCode::InvalidRequest { reason }.into_response(),
    };

    let service_id = if let Some(name) = &q.service {
        state.db.resolve_service_id(name).await.ok().flatten()
    } else {
        None
    };

    match state
        .db
        .query_request_metrics(service_id, since, until, bucket_ms)
        .await
    {
        Ok(buckets) => {
            let resp = MetricsResponse {
                buckets: buckets
                    .into_iter()
                    .map(|b: MetricBucket| MetricBucketResponse {
                        service: b.service,
                        bucket_start: b.bucket_start,
                        request_count: b.request_count,
                        prompt_tokens: b.prompt_tokens,
                        completion_tokens: b.completion_tokens,
                        avg_duration_ms: b.avg_duration_ms,
                        error_count: b.error_count,
                        rejected_count: b.rejected_count,
                        avg_ttft_ms: b.avg_ttft_ms,
                        output_tps: b.output_tps,
                        input_tps: b.input_tps,
                        effective_tps: b.effective_tps,
                    })
                    .collect(),
            };
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(e) => ApiErrorCode::QueryFailed {
            reason: e.to_string(),
        }
        .into_response(),
    }
}

/// The narrowest bucket. A narrower one that is asked for becomes this.
const MIN_BUCKET_MS: i64 = 1_000;

/// How many buckets a range may take, for each service. All that is kept fits
/// into buckets of one minute.
const MAX_BUCKETS: i64 = 11_000;

/// The width of a bucket for `[since, until]`, or what is wrong with it.
fn bucket_width_ms(bucket: &str, since: i64, until: i64) -> Result<i64, String> {
    let ms = parse_duration_ms(bucket)
        .ok()
        .and_then(|ms| i64::try_from(ms).ok())
        .ok_or_else(|| format!("invalid bucket: {bucket}"))?
        .max(MIN_BUCKET_MS);
    let buckets = until.saturating_sub(since) / ms;
    if buckets > MAX_BUCKETS {
        return Err(format!(
            "the bucket {bucket} is too small for the range: it takes {buckets} buckets, \
             and the most is {MAX_BUCKETS}"
        ));
    }
    Ok(ms)
}

#[derive(Debug, Deserialize)]
pub struct RestartsQuery {
    pub service: Option<String>,
    pub since: Option<i64>,
    pub until: Option<i64>,
}

#[utoipa::path(
    summary = "Get auto-restart firings",
    get,
    path = "/api/restarts",
    params(
        ("service" = Option<String>, Query, description = "Filter to one service name"),
        ("since" = Option<i64>, Query, description = "Earliest at_ms, inclusive (default: 1h ago)"),
        ("until" = Option<i64>, Query, description = "Latest at_ms, inclusive (default: now)"),
    ),
    responses((status = 200, body = RestartsResponse), (status = 500, body = ApiError, description = "query_failed"))
)]
pub async fn get_restarts(
    State(state): State<AppState>,
    Query(q): Query<RestartsQuery>,
) -> Response {
    let now = ananke_time::now_unix_ms();
    let until = q.until.unwrap_or(now);
    let since = q.since.unwrap_or(now - 3_600_000);

    let service_id = if let Some(name) = &q.service {
        state.db.resolve_service_id(name).await.ok().flatten()
    } else {
        None
    };
    // An unknown service name matches nothing rather than everything.
    if q.service.is_some() && service_id.is_none() {
        let resp = RestartsResponse { restarts: vec![] };
        return (StatusCode::OK, Json(resp)).into_response();
    }

    match state
        .db
        .query_service_restarts(service_id, since, until)
        .await
    {
        Ok(rows) => {
            let resp = RestartsResponse {
                restarts: rows
                    .into_iter()
                    .map(|(service, r)| ServiceRestartEntry {
                        service,
                        at_ms: r.at_ms,
                        trigger: r.trigger,
                        detail: r.detail,
                        run_id: r.run_id,
                    })
                    .collect(),
            };
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(e) => ApiErrorCode::QueryFailed {
            reason: e.to_string(),
        }
        .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct FailuresQuery {
    pub service: Option<String>,
    pub since: Option<i64>,
    pub until: Option<i64>,
}

#[utoipa::path(
    summary = "Get service failures",
    get,
    path = "/api/failures",
    params(
        ("service" = Option<String>, Query, description = "Filter to one service name"),
        ("since" = Option<i64>, Query, description = "Earliest at_ms, inclusive (default: 1h ago)"),
        ("until" = Option<i64>, Query, description = "Latest at_ms, inclusive (default: now)"),
    ),
    responses((status = 200, body = FailuresResponse), (status = 500, body = ApiError, description = "query_failed"))
)]
pub async fn get_failures(
    State(state): State<AppState>,
    Query(q): Query<FailuresQuery>,
) -> Response {
    let now = ananke_time::now_unix_ms();
    let until = q.until.unwrap_or(now);
    let since = q.since.unwrap_or(now - 3_600_000);

    let service_id = match &q.service {
        None => None,
        Some(name) => match state.db.resolve_service_id(name).await {
            Ok(Some(id)) => Some(id),
            // An unknown service name matches nothing rather than everything.
            Ok(None) => {
                let resp = FailuresResponse { failures: vec![] };
                return (StatusCode::OK, Json(resp)).into_response();
            }
            Err(e) => {
                return ApiErrorCode::QueryFailed {
                    reason: e.to_string(),
                }
                .into_response();
            }
        },
    };

    match state
        .db
        .query_service_failures(service_id, since, until)
        .await
    {
        Ok(rows) => {
            let resp = FailuresResponse {
                failures: rows
                    .into_iter()
                    .map(|(service, f)| ServiceFailureEntry {
                        service,
                        at_ms: f.at_ms,
                        kind: f.kind,
                        message: f.verdict(),
                        run_id: f.run_id,
                    })
                    .collect(),
            };
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(e) => ApiErrorCode::QueryFailed {
            reason: e.to_string(),
        }
        .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct DeviceSamplesQuery {
    pub device: Option<String>,
    pub since: Option<i64>,
    pub until: Option<i64>,
}

#[utoipa::path(
    summary = "Get device memory samples",
    get,
    path = "/api/devices/samples",
    params(
        ("device" = Option<String>, Query, description = "Filter to one device (e.g. \"gpu:0\", \"cpu\")"),
        ("since" = Option<i64>, Query, description = "Earliest timestamp_ms (default: 1h ago)"),
        ("until" = Option<i64>, Query, description = "Latest timestamp_ms (default: now)"),
    ),
    responses((status = 200, body = DeviceSamplesResponse), (status = 500, body = ApiError, description = "query_failed"))
)]
pub async fn get_device_samples(
    State(state): State<AppState>,
    Query(q): Query<DeviceSamplesQuery>,
) -> Response {
    let now = ananke_time::now_unix_ms();
    let until = q.until.unwrap_or(now);
    let since = q.since.unwrap_or(now - 3_600_000);

    match state
        .db
        .query_device_samples(q.device.as_deref(), since, until)
        .await
    {
        Ok(samples) => {
            let resp = DeviceSamplesResponse {
                samples: samples
                    .into_iter()
                    .map(|s| DeviceSampleResponse {
                        device: s.device,
                        timestamp_ms: s.timestamp_ms,
                        total_bytes: s.total_bytes,
                        free_bytes: s.free_bytes,
                        used_bytes: s.used_bytes,
                    })
                    .collect(),
            };
            (StatusCode::OK, Json(resp)).into_response()
        }
        Err(e) => ApiErrorCode::QueryFailed {
            reason: e.to_string(),
        }
        .into_response(),
    }
}

pub fn register(router: Router, state: AppState) -> Router {
    let mgmt: Router = Router::new()
        .route("/api/metrics", get(get_metrics))
        .route("/api/restarts", get(get_restarts))
        .route("/api/failures", get(get_failures))
        .route("/api/devices/samples", get(get_device_samples))
        .with_state(state);
    router.merge(mgmt)
}
