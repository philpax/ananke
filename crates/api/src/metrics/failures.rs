//! `GET /api/failures` — service failures within a time window.

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::shared::FailureKind;

/// `GET /api/failures` response body.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, ToSchema)]
pub struct FailuresResponse {
    /// Failures within the requested window, oldest first.
    pub failures: Vec<ServiceFailureEntry>,
}

/// One failure, with the service it belongs to: what the service detail lists
/// as `recent_failures`, for views across services.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, ToSchema)]
pub struct ServiceFailureEntry {
    /// Service name.
    pub service: String,
    /// Wall-clock timestamp of the failure (ms since epoch).
    pub at_ms: i64,
    /// What went wrong. Every kind is a start that failed, except `crashed` and
    /// `auto_restart_loop`, which happen to a service that was running, and
    /// `exit_unconfirmed`, which can happen at any time.
    pub kind: FailureKind,
    /// Human-readable reason, and what the daemon did about it at the time. The
    /// run's log ends with it.
    pub message: String,
    /// The run whose log ends with the reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<i64>,
}
