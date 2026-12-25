//! Helpers that build axum `Response`s for the OpenAI-compat surface.
//!
//! The error type itself lives one level up at [`crate::api::errors::
//! ApiErrorCode`] — that's the single source of truth for slug, status,
//! kind, and message. The thin wrappers here exist so the OpenAI
//! handlers stay readable (`return errors::bad_request(reason)`) without
//! callers having to spell out the enum variant inline. Failures to resolve
//! or to start a model go through [`crate::api::openai::route`]. New error classes should be added by extending
//! `ApiErrorCode`, not by adding free functions here.

use ananke_proxy::errors::Subject;
use axum::response::{IntoResponse, Response};

use crate::api::errors::ApiErrorCode;

pub fn start_failed(model: &str, reason: &str) -> Response {
    ApiErrorCode::StartFailed {
        subject: Subject::Model(model.into()),
        reason: reason.to_string(),
    }
    .into_response()
}

pub fn upstream_unavailable(reason: impl Into<String>) -> Response {
    ApiErrorCode::UpstreamUnavailable {
        reason: reason.into(),
    }
    .into_response()
}

pub fn not_implemented(path: &str) -> Response {
    ApiErrorCode::NotImplemented {
        path: path.to_string(),
    }
    .into_response()
}

pub fn bad_request(reason: impl Into<String>) -> Response {
    ApiErrorCode::InvalidRequest {
        reason: reason.into(),
    }
    .into_response()
}
