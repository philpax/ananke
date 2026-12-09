//! The template-tagged `RawService` enum that dispatches between the
//! llama-cpp and command service variants, plus the shared accessors both
//! variants expose through it.

use serde::Deserialize;

use crate::parse::{RawCommandService, RawLlamaCppService, RawServiceCommon};

/// Template-tagged service: the `template = "llama-cpp" | "command"` field
/// selects a variant. Each variant flattens `RawServiceCommon` so all shared
/// fields appear at the top level of the service table in TOML.
#[derive(Debug, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(tag = "template", rename_all = "kebab-case")]
pub enum RawService {
    /// Both variants are boxed: each inner struct flattens
    /// `RawServiceCommon` and so runs to several hundred bytes, and the
    /// llama-cpp side carries ~1 KiB of optional knobs on top. Boxing
    /// keeps `RawService` pointer-sized and the two variants uniform,
    /// mirroring the boxing on the validated
    /// [`crate::validate::TemplateConfig`].
    LlamaCpp(Box<RawLlamaCppService>),
    /// A plain command service: arbitrary argv under ananke's lifecycle.
    Command(Box<RawCommandService>),
}

impl RawService {
    /// The shared fields of whichever variant this service is.
    pub fn common(&self) -> &RawServiceCommon {
        match self {
            RawService::LlamaCpp(s) => &s.common,
            RawService::Command(s) => &s.common,
        }
    }

    /// Mutable access to the shared fields, for merge and validation passes.
    pub fn common_mut(&mut self) -> &mut RawServiceCommon {
        match self {
            RawService::LlamaCpp(s) => &mut s.common,
            RawService::Command(s) => &mut s.common,
        }
    }

    /// The `template` value that selected this variant.
    pub fn template_label(&self) -> &'static str {
        match self {
            RawService::LlamaCpp(_) => "llama-cpp",
            RawService::Command(_) => "command",
        }
    }

    /// Return the start queue depth, falling back to the
    /// `RawServiceCommon.start_queue_depth` effective default when unset.
    pub fn start_queue_depth(&self) -> usize {
        self.common()
            .start_queue_depth
            .unwrap_or(crate::parse::EFFECTIVE_DEFAULT_RAW_SERVICE_COMMON_START_QUEUE_DEPTH)
    }
}

/// The config-schema registry for this module (see `ananke-config-schema`).
#[cfg(feature = "config-schema")]
pub const SCHEMA_TYPES: &[ananke_config_schema::ConfigSpecRef] =
    &[ananke_config_schema::ConfigSpecRef::Enum(
        SCHEMA_RAW_SERVICE,
    )];
