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
    /// argv to execute. Accepts placeholders (see below).
    #[config_schema(doc_default = "*required*")]
    pub command: Option<Vec<String>>,
    /// Working directory for the spawned process.
    pub workdir: Option<PathBuf>,
    /// Memory reservation (see [Resource Allocation](#resource-allocation)).
    /// Required for command services.
    pub allocation: Option<RawAllocation>,
    /// Upstream port ananke's reverse proxy should forward to. When absent, ananke
    /// picks one from the daemon's private-port pool and substitutes it into
    /// `command`/`env` via the `${port}` placeholder. Set explicitly when the
    /// external service binds a fixed port (e.g. a docker container exposing 18188
    /// on the host). If ananke has assigned the port to another service, that one
    /// moves to a free port. Several services can set the same port, but only one
    /// of them can run at a time: a start fails while another service is still on
    /// the port. A running service takes a changed port at its next start.
    #[config_schema(doc_default = "auto-assigned")]
    pub private_port: Option<u16>,
    /// Optional argv run at drain time after SIGTERM-then-SIGKILL completes. Useful
    /// for external services that don't stop via signal - e.g. a docker-run wrapper
    /// where SIGTERM reaches the host shell but the container needs an explicit
    /// `docker stop`. Accepts the same placeholder substitutions as `command`.
    /// Rejected alongside `[service.container]`, whose runtime does its own
    /// cleanup.
    pub shutdown_command: Option<Vec<String>>,
    /// Opt the service into the OpenAI-compatible multiplexer (see [OpenAI
    /// Proxy](#openai-proxy)).
    pub openai_proxy: Option<RawOpenAiProxy>,
    /// Run the service in a container (see [Container
    /// Workloads](#container-workloads)).
    pub container: Option<RawContainerConfig>,
}

/// `[service.openai_proxy]` block. Marks a `command` service as fronting
/// an upstream OpenAI-compatible API (vLLM, TGI, SGLang, …) so ananke's
/// allocator and lifecycle apply uniformly with the llama.cpp services.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawOpenAiProxy {
    /// Model name the upstream server was started with (e.g. via
    /// `--served-model-name`). ananke rewrites the JSON `model` field to this value
    /// before forwarding.
    pub upstream_model: Option<SmolStr>,
}
