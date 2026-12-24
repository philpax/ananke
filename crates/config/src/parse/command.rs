//! The `command` template variant: `RawCommandService`, its allocation
//! table, and the OpenAI-proxy opt-in.

use std::path::PathBuf;

use ananke_config_schema::ConfigSchema;
use serde::Deserialize;
use smol_str::SmolStr;

use crate::parse::{RawAllocation, RawContainerConfig, RawServiceCommon};

/// A raw `command`-template service: arbitrary argv plus optional
/// allocation and OpenAI-proxy blocks.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawCommandService {
    /// Fields shared with every template variant, flattened at top level.
    #[serde(flatten)]
    pub common: RawServiceCommon,
    /// The program and its arguments. Accepts
    /// [placeholders](services.md#placeholders).
    #[config_schema(doc_default = "*required*")]
    pub command: Option<Vec<String>>,
    /// Accepted, but not used yet. The program runs in the daemon's working
    /// directory.
    pub workdir: Option<PathBuf>,
    /// Memory to reserve. See [Allocation](#allocation).
    #[config_schema(doc_default = "*required*")]
    pub allocation: Option<RawAllocation>,
    /// The port the program listens on. Set it for a program whose port is fixed.
    /// Unset, ananke picks one and passes it as `${port}`.
    #[config_schema(doc_default = "auto-assigned")]
    pub private_port: Option<u16>,
    /// A command to run after the process has been stopped, for a wrapper that
    /// leaves something running, such as a script that calls `docker run`. Accepts
    /// the same placeholders as `command`.
    pub shutdown_command: Option<Vec<String>>,
    /// Serve this program through the OpenAI API too. See [OpenAI
    /// proxy](#openai-proxy).
    pub openai_proxy: Option<RawOpenAiProxy>,
    /// Run the service in a container. See [Container settings](containers.md).
    pub container: Option<RawContainerConfig>,
}

/// `[service.openai_proxy]` block. Marks a `command` service as fronting
/// an upstream OpenAI-compatible API (vLLM, TGI, SGLang, …) so ananke's
/// allocator and lifecycle apply uniformly with the llama.cpp services.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawOpenAiProxy {
    /// The name the program knows the model by, such as the one given to vLLM with
    /// `--served-model-name`.
    pub upstream_model: Option<SmolStr>,
}
