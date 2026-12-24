//! `POST /v1/completions` — request envelope.

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::openai::passthrough_schema;

/// `POST /v1/completions` request envelope.
///
/// The daemon routes on `model`, and sets `stream_options.include_usage` on a
/// streaming request that leaves it unset. All other keys are forwarded
/// verbatim to the upstream service, unless the service's filters change them.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct CompletionEnvelope {
    /// Model name (maps to an ananke service name).
    pub model: String,
    /// Arbitrary other keys passed through to the upstream.
    #[serde(flatten)]
    #[schema(schema_with = passthrough_schema)]
    pub extra: serde_json::Value,
}
