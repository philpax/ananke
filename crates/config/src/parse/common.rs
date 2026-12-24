//! Fields and sub-tables shared across every template variant: the
//! `RawServiceCommon` block flattened into each service, plus its nested
//! tracking, filters, device-placement, health, and container tables.

use std::collections::BTreeMap;

use ananke_api::shared::{Lifecycle, modality::Modality};
use ananke_config_schema::ConfigSchema;
use serde::Deserialize;
use smol_str::SmolStr;

use crate::{
    parse::RawAutoRestart,
    placement::{PlacementPolicy, SplitMode},
};

/// Fields shared by every template variant. Flattened into each variant so
/// users write `name = "x"` at the top level of `[[service]]` rather than
/// under a nested table.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawServiceCommon {
    /// Unique service identifier.
    #[config_schema(doc_default = "*required*")]
    pub name: Option<SmolStr>,
    /// Name of the service to take unset settings from. See [Share settings between
    /// services](../how-to/share-settings.md).
    pub extends: Option<SmolStr>,
    /// The service's previous name. Its history moves to the new name when the
    /// daemon starts. See [Rename or replace a
    /// service](../how-to/rename-service.md).
    pub migrate_from: Option<SmolStr>,
    /// Port that clients can reach this service on directly.
    #[config_schema(doc_default = "*required*")]
    pub port: Option<u16>,
    /// `"on_demand"` starts the service for a request and stops it when idle.
    /// `"persistent"` keeps it running. See [Eviction, priorities, and
    /// lifecycles](../explanation/eviction.md).
    pub lifecycle: Option<Lifecycle>,
    /// Which services this one may [evict](../explanation/eviction.md) while they
    /// are busy: those with a lower number.
    #[config_schema(default = crate::docs::DEFAULT_SERVICE_PRIORITY, inherits_defaults)]
    pub priority: Option<u8>,
    /// How long an on-demand service stays loaded without a request.
    #[config_schema(duration, default = crate::docs::DEFAULT_IDLE_TIMEOUT_MS, inherits_defaults)]
    pub idle_timeout: Option<String>,
    /// Description shown in `/api/services` and the web dashboard.
    pub description: Option<String>,
    /// `"chat"` or `"embedding"`, shown to clients and in the web dashboard. The API
    /// leaves the field out for `"chat"`. On a `llama-cpp` service, `"embedding"`
    /// also passes `--embeddings`, and the GGUF decides the pooling.
    pub modality: Option<Modality>,
    /// Changes made to each request. See [Request filters](#request-filters).
    pub filters: Option<RawFilters>,
    /// Values returned through the API. See [Metadata](#metadata).
    pub metadata: Option<BTreeMap<String, toml::Value>>,
    /// Which devices the service may use, and how it is split across them. See
    /// [Devices](#devices).
    pub devices: Option<RawServiceDevices>,
    /// Arguments added to the end of llama-server's command line. A `command`
    /// service accepts them, but does not use them.
    pub extra_args: Option<Vec<String>>,
    /// Arguments added after the `extra_args` that this service inherits through
    /// `extends`, rather than replacing them.
    pub extra_args_append: Option<Vec<String>>,
    /// Environment variables for the process. The values accept
    /// [placeholders](#placeholders), except on a `llama-cpp` service outside a
    /// container.
    pub env: Option<BTreeMap<String, String>>,
    /// Whether the process also gets the daemon's environment, which `env`
    /// overrides. With `false`, it gets only `env` and `CUDA_VISIBLE_DEVICES`.
    /// Containers never inherit it.
    #[config_schema(default = true)]
    pub env_inherit: Option<bool>,
    /// How ananke tells that the service is ready. See [Health
    /// check](#health-check).
    pub health: Option<RawHealth>,
    /// How long to wait after the last request in flight ends before sending
    /// SIGTERM. Skipped when there was none.
    #[config_schema(duration, default = crate::docs::DEFAULT_DRAIN_TIMEOUT_MS)]
    pub drain_timeout: Option<String>,
    /// How long a running service has to exit after SIGTERM before SIGKILL. A
    /// service that is still starting, or that ananke stops for using too much
    /// memory, gets a fixed, short time instead. `daemon.shutdown_timeout` still
    /// limits the whole of a daemon shutdown.
    #[config_schema(duration, default = crate::docs::DEFAULT_STOP_GRACE_MS)]
    pub stop_grace: Option<String>,
    /// Extra time for requests that are still in flight after `drain_timeout`.
    #[config_schema(duration, default = crate::docs::DEFAULT_EXTENDED_STREAM_DRAIN_MS)]
    pub extended_stream_drain: Option<String>,
    /// How long one request may take. Unset, `[openai_api]
    /// max_request_duration` applies.
    #[config_schema(duration, default = crate::docs::DEFAULT_MAX_REQUEST_DURATION_MS)]
    pub max_request_duration: Option<String>,
    /// How many requests may wait for this service to start. Further ones are
    /// rejected.
    #[config_schema(default = crate::docs::DEFAULT_START_QUEUE_DEPTH, inherits_defaults)]
    pub start_queue_depth: Option<usize>,
    /// Where to measure the service's memory use. See [Tracking](#tracking).
    pub tracking: Option<RawTracking>,
    /// Watchdogs that restart a service which has stopped working. See
    /// [Auto-restart settings](auto-restart.md).
    pub auto_restart: Option<RawAutoRestart>,
}

/// `[service.tracking]` block. Optional per-service hints that adjust how
/// the snapshotter attributes observed VRAM/RSS to the service.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawTracking {
    /// Cgroup v2 path to measure, including every cgroup below it. It has to be
    /// absolute and have no trailing slash, such as
    /// `/system.slice/ananke-comfyui.slice`.
    pub cgroup_parent: Option<SmolStr>,
}

/// `[service.filters]` request-scrubbing rules applied before a request is
/// forwarded to the service.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawFilters {
    /// JSON keys to remove from the request body.
    pub strip_params: Option<Vec<String>>,
    /// JSON keys to set in the request body, after `strip_params`.
    pub set_params: Option<BTreeMap<String, toml::Value>>,
}

/// `[service.devices]` block: placement mode and the GPU allow-list.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawServiceDevices {
    /// Whether the service may use GPUs, host memory, or both. The policies are
    /// below.
    pub placement: Option<PlacementPolicy>,
    /// The GPUs the service may use, by id.
    #[config_schema(doc_default = "all GPUs")]
    pub gpu_allow: Option<Vec<u32>>,
    /// Memory to reserve on each device, in MiB, instead of the estimate. The keys
    /// are `"cpu"` and `"gpu:N"`. It cannot be empty or hold a zero, and `gpu-only`
    /// rejects `"cpu"`.
    pub placement_override: Option<BTreeMap<String, u64>>,
    /// VRAM (MiB) to keep free on each GPU when placing this service, on top of what
    /// `[devices]` reserves.
    #[config_schema(default = 0)]
    pub gpu_headroom_mb: Option<u64>,
    /// How a `llama-cpp` service is divided across GPUs: `"layer"`, `"row"`, or
    /// `"tensor"` (`--split-mode`). See [Split modes](#split-modes).
    pub split: Option<SplitMode>,
    /// Each GPU's share in the `row` and `tensor` modes: one positive number per
    /// allowed GPU, in order of GPU id. Only the ratio matters, to four decimal
    /// places. Unset, the shares are equal.
    pub tensor_split_weights: Option<Vec<f32>>,
}

/// `[service.health]` block: HTTP readiness probe for the child.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawHealth {
    /// HTTP path that has to answer with a 2xx status before the service counts as
    /// running. An empty string disables the check, and the service counts as
    /// running as soon as it is spawned.
    #[config_schema(default = "/v1/models")]
    pub http: Option<String>,
    /// How long a service may take to pass its first probe. When this runs out, the
    /// service is stopped and disabled with the reason `health_timeout`.
    #[config_schema(duration, default = crate::docs::DEFAULT_HEALTH_TIMEOUT_MS)]
    pub timeout: Option<String>,
    /// Time between probes. Each probe waits up to 2 seconds for an answer.
    #[config_schema(duration, default = crate::docs::DEFAULT_HEALTH_PROBE_INTERVAL_MS)]
    pub probe_interval: Option<String>,
}
