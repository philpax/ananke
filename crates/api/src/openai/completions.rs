//! `POST /v1/completions` — request envelope.

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::openai::passthrough_schema;

/// `POST /v1/completions` request envelope.
///
/// The daemon routes on `model` and forwards the other keys to the upstream
/// service. "Proxy behaviour" in `docs/api.md` lists the keys it can change on
/// the way.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct CompletionEnvelope {
    /// Model name: an ananke service's name, or one of its aliases.
    pub model: String,
    /// Arbitrary other keys passed through to the upstream.
    #[serde(flatten)]
    #[schema(schema_with = passthrough_schema)]
    pub extra: serde_json::Value,
}
