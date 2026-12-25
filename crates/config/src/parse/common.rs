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
    /// Name of a parent service to inherit from. See [Service
    /// Inheritance](#service-inheritance).
    pub extends: Option<SmolStr>,
    /// Old service name to preserve database history from. See [Service
    /// Migration](#service-migration).
    pub migrate_from: Option<SmolStr>,
    /// Public-facing port for the service's reverse proxy.
    #[config_schema(doc_default = "*required*")]
    pub port: Option<u16>,
    /// `"on_demand"` or `"persistent"` (see [Lifecycle](#lifecycle)).
    pub lifecycle: Option<Lifecycle>,
    /// Eviction priority; higher wins eviction contests.
    #[config_schema(default = crate::docs::DEFAULT_SERVICE_PRIORITY, inherits_defaults)]
    pub priority: Option<u8>,
    /// How long an on-demand service stays loaded without a request. `"never"` keeps
    /// it loaded until something else needs its memory (see [Lifecycle](#lifecycle)).
    #[config_schema(duration, default = crate::docs::DEFAULT_IDLE_TIMEOUT_MS, inherits_defaults)]
    pub idle_timeout: Option<String>,
    /// Human-readable description exposed through `/v1/models` and `/api/services`.
    pub description: Option<String>,
    /// Group the web UI shows the service under, outermost first, such as
    /// `"Qwen4 35B/Long context"` (see [Groups](#groups)).
    pub group: Option<String>,
    /// `"chat"` or `"embedding"` (see [Embedding Services](#embedding-services)).
    /// On `llama-cpp` services, `"embedding"` also passes `--embeddings` to
    /// llama-server. Any other string is a hard config error.
    pub modality: Option<Modality>,
    /// Whether `GET /v1/models` lists the service. An unlisted service still
    /// answers requests that name it (see [Model listing](#model-listing)).
    #[config_schema(default = true)]
    pub listed: Option<bool>,
    /// Largest prompt the service accepts, in tokens. `command` services only (see
    /// [Context limits](#context-limits)).
    pub max_input_tokens: Option<u32>,
    /// Largest completion the service generates, in tokens. `command` services only
    /// (see [Context limits](#context-limits)).
    pub max_tokens: Option<u32>,
    /// Further model names that the service answers to (see [Aliases](#aliases)).
    pub alias: Option<Vec<RawAlias>>,
    /// Changes made to each request before forwarding (see [Request
    /// Filters](#request-filters)).
    pub filters: Option<RawFilters>,
    /// Arbitrary values exposed through the API (see [Metadata](#metadata)).
    pub metadata: Option<BTreeMap<String, toml::Value>>,
    /// Which devices the service may use, and how it is split across them (see
    /// [Placement](#placement)).
    pub devices: Option<RawServiceDevices>,
    /// Extra argv appended to the service's launch command.
    pub extra_args: Option<Vec<String>>,
    /// Extra argv appended to the inherited list (use with `extends`; concatenated
    /// with parent's list).
    pub extra_args_append: Option<Vec<String>>,
    /// Environment variables set on the spawned process. Accepts `${port}`,
    /// `${gpu_ids}`, `${reserve_mb}`, `${model}`, `${name}` placeholders.
    pub env: Option<BTreeMap<String, String>>,
    /// Whether the child process inherits the daemon's environment (`$PATH`,
    /// `$HOME`, locale, …). Per-service `env` entries override individual inherited
    /// keys. Set `false` to start with a clean environment containing only the
    /// variables in `env` plus `CUDA_VISIBLE_DEVICES`.
    #[config_schema(default = true)]
    pub env_inherit: Option<bool>,
    /// Readiness probe (see [Health Checks](#health-checks)).
    pub health: Option<RawHealth>,
    /// Tail grace after in-flight requests end, before SIGTERM; skipped when drain
    /// starts idle.
    #[config_schema(duration, default = crate::docs::DEFAULT_DRAIN_TIMEOUT_MS)]
    pub drain_timeout: Option<String>,
    /// Time from SIGTERM to SIGKILL for running-service stops, evictions, idle
    /// expiry and daemon shutdown. Startup and watchdog fast-kill grace periods are
    /// unchanged. `daemon.shutdown_timeout` remains the overall daemon shutdown
    /// bound.
    #[config_schema(duration, default = crate::docs::DEFAULT_STOP_GRACE_MS)]
    pub stop_grace: Option<String>,
    /// Extra grace granted to in-flight streaming requests during drain.
    #[config_schema(duration, default = crate::docs::DEFAULT_EXTENDED_STREAM_DRAIN_MS)]
    pub extended_stream_drain: Option<String>,
    /// Cap on wall-clock duration of a single proxied request. Falls back to
    /// `[openai_api] max_request_duration`.
    #[config_schema(duration, default = crate::docs::DEFAULT_MAX_REQUEST_DURATION_MS)]
    pub max_request_duration: Option<String>,
    /// Concurrency cap on pending start requests before `QueueFull` rejection.
    #[config_schema(default = crate::docs::DEFAULT_START_QUEUE_DEPTH, inherits_defaults)]
    pub start_queue_depth: Option<usize>,
    /// How memory use is attributed to the service (see [Tracking](#tracking)).
    pub tracking: Option<RawTracking>,
    /// Self-healing restart policy (see [Auto-restart](#auto-restart)). A service
    /// that sets any `auto_restart` field replaces `[defaults.auto_restart]`
    /// entirely.
    pub auto_restart: Option<RawAutoRestart>,
}

/// A `[[service.alias]]` block: one more model name for the service.
#[derive(Debug, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct RawAlias {
    /// Model name that clients send. Unique among every service name and alias.
    pub name: SmolStr,
    /// JSON key/value pairs to set on the body of a request that uses this name,
    /// after the service's `filters`. Setting `model` is an error.
    pub set_params: Option<BTreeMap<String, toml::Value>>,
    /// Whether `GET /v1/models` lists the alias. Independent of the service's own
    /// `listed`.
    #[config_schema(default = true)]
    pub listed: Option<bool>,
}

/// `[service.tracking]` block. Optional per-service hints that adjust how
/// the snapshotter attributes observed VRAM/RSS to the service.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawTracking {
    /// Cgroup v2 path under which the service's actual workload pids live. Used by
    /// services whose workload runs in a container and is therefore reparented out
    /// of the daemon's process tree, so descendant-pid attribution can't reach it.
    /// Pids whose `/proc/<pid>/cgroup` path equals this value or sits inside its
    /// subtree are summed into the service's observed peak. Must be an absolute
    /// cgroup path (no trailing slash).
    pub cgroup_parent: Option<SmolStr>,
}

/// `[service.filters]` request-scrubbing rules applied before a request is
/// forwarded to the service.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawFilters {
    /// JSON keys to remove from the request body before forwarding.
    pub strip_params: Option<Vec<String>>,
    /// JSON key/value pairs to set on the request body before forwarding.
    pub set_params: Option<BTreeMap<String, toml::Value>>,
}

/// `[service.devices]` block: placement mode and the GPU allow-list.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawServiceDevices {
    /// Placement policy (see below).
    pub placement: Option<PlacementPolicy>,
    /// Restrict the service to these GPU ids.
    #[config_schema(doc_default = "all `[devices]` GPUs")]
    pub gpu_allow: Option<Vec<u32>>,
    /// Hand-pin VRAM (MiB) per device slot. Keys: `"cpu"` or `"gpu:N"`. Overrides
    /// the estimator's per-slot distribution. Must be non-empty if present; zero
    /// values and `cpu` keys under `gpu-only` are rejected.
    pub placement_override: Option<BTreeMap<String, u64>>,
    /// Extra per-GPU VRAM (MiB) to keep free when placing *this* service, added on
    /// top of the global `[devices]` reserve. Lets a single model be packed more
    /// conservatively without bypassing the estimator.
    #[config_schema(default = 0)]
    pub gpu_headroom_mb: Option<u64>,
    /// Multi-GPU split mode for llama.cpp services: `"layer"`, `"row"`, `"tensor"`.
    /// Maps to llama.cpp's `--split-mode`. See [Multi-GPU split
    /// modes](#multi-gpu-split-modes) for constraints.
    pub split: Option<SplitMode>,
    /// Optional per-GPU weights for the `--tensor-split` ratio in sharded
    /// (`row`/`tensor`) modes. One positive weight per allowed GPU, in ascending
    /// GPU-id order. Unset gives an equal `1,1,...` split. Use this for
    /// heterogeneous GPUs (e.g. weight by relative memory bandwidth). Weights are
    /// meaningful to four decimal places; additional precision is rounded when
    /// converting to the integer `--tensor-split` ratio. See [Multi-GPU split
    /// modes](#multi-gpu-split-modes).
    pub tensor_split_weights: Option<Vec<f32>>,
}

/// `[service.health]` block: HTTP readiness probe for the child.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawHealth {
    /// HTTP path to probe for readiness. Set to `""` (empty string) to disable the
    /// health check entirely - the service transitions to Running immediately after
    /// spawn, with no readiness probe.
    #[config_schema(default = "/v1/models")]
    pub http: Option<String>,
    /// How long a start may take to pass its health check before it counts as
    /// failed (see [Failed starts](#failed-starts)).
    #[config_schema(duration, default = crate::docs::DEFAULT_HEALTH_TIMEOUT_MS)]
    pub timeout: Option<String>,
    /// Cadence between health probes.
    #[config_schema(duration, default = crate::docs::DEFAULT_HEALTH_PROBE_INTERVAL_MS)]
    pub probe_interval: Option<String>,
}
