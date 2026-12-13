//! Fields and sub-tables shared across every template variant: the
//! `RawServiceCommon` block flattened into each service, plus its nested
//! tracking, filters, device-placement, health, and container tables.

use std::collections::BTreeMap;

use ananke_api::shared::{Lifecycle, modality::Modality};
use serde::Deserialize;
use smol_str::SmolStr;

use crate::{
    parse::RawAutoRestart,
    placement::{PlacementPolicy, SplitMode},
};

/// Fields shared by every template variant. Flattened into each variant so
/// users write `name = "x"` at the top level of `[[service]]` rather than
/// under a nested table.
#[derive(Debug, Default, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawServiceCommon {
    /// Service name, the key used by the API and CLI.
    #[config_schema(validate_required)]
    pub name: Option<SmolStr>,
    /// Name of another service whose fields are merged under this one.
    #[config_schema(doc_default = "none")]
    pub extends: Option<SmolStr>,
    /// Previous name this service is migrated from, for database reparenting.
    #[config_schema(doc_default = "none")]
    pub migrate_from: Option<SmolStr>,
    /// Public port clients connect to.
    #[config_schema(validate_required)]
    pub port: Option<u16>,
    /// When the service starts and stops: `"persistent"` or `"on_demand"`.
    #[serde(default)]
    pub lifecycle: Lifecycle,
    /// Start priority; lower numbers start first.
    #[config_schema(effective_default = crate::docs::DEFAULT_SERVICE_PRIORITY, inherits_defaults)]
    pub priority: Option<u8>,
    /// How long an idle on-demand service may stay up.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_IDLE_TIMEOUT_MS, inherits_defaults)]
    pub idle_timeout: Option<String>,
    /// Free-form description surfaced through the management API.
    #[config_schema(doc_default = "none")]
    pub description: Option<String>,
    /// What kind of OpenAI endpoint the service serves: `"chat"`
    /// (default) or `"embedding"`. Embedding services advertise
    /// themselves through `/v1/models` + `/api/services` with a typed
    /// `modality` field clients can filter on, and the frontend renders
    /// an `embedding` badge alongside the service name. Unknown strings
    /// are a hard config error at parse time rather than a silent fall
    /// back to chat.
    #[serde(default)]
    pub modality: Modality,
    /// Request-scrubbing rules applied before forwarding.
    #[config_schema(doc_default = "none")]
    pub filters: Option<RawFilters>,
    /// Arbitrary key/value metadata attached to the service, exposed through
    /// the management API and usable for service discovery.
    #[config_schema(doc_default = "none")]
    pub metadata: Option<BTreeMap<String, toml::Value>>,
    /// Which GPUs and split the service is allowed to use.
    #[config_schema(doc_default = "none")]
    pub devices: Option<RawServiceDevices>,
    /// Extra arguments appended to the resolved command line.
    #[config_schema(doc_default = "none")]
    pub extra_args: Option<Vec<String>>,
    /// Extra arguments appended after any inherited `extra_args`.
    #[config_schema(doc_default = "none")]
    pub extra_args_append: Option<Vec<String>>,
    /// Environment variables set on the child process.
    #[config_schema(doc_default = "none")]
    pub env: Option<BTreeMap<String, String>>,
    /// Whether the child process inherits the daemon's environment
    /// (default `true`). When `false`, the child sees only the
    /// variables in `env` plus `CUDA_VISIBLE_DEVICES`.
    #[config_schema(effective_default = true)]
    pub env_inherit: Option<bool>,
    /// HTTP readiness probe for the child.
    #[config_schema(doc_default = "none")]
    pub health: Option<RawHealth>,
    /// Tail grace after in-flight requests end, before sending SIGTERM.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_DRAIN_TIMEOUT_MS)]
    pub drain_timeout: Option<String>,
    /// SIGTERM-to-SIGKILL grace for a running service (default 10 seconds).
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_STOP_GRACE_MS)]
    pub stop_grace: Option<String>,
    /// How long to keep streaming drained connections open after the child exits.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_EXTENDED_STREAM_DRAIN_MS)]
    pub extended_stream_drain: Option<String>,
    /// Maximum wall-clock time for a single inference request.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_MAX_REQUEST_DURATION_MS)]
    pub max_request_duration: Option<String>,
    /// Capacity of the queue for requests arriving while the service is starting.
    #[config_schema(effective_default = crate::docs::DEFAULT_START_QUEUE_DEPTH, inherits_defaults)]
    pub start_queue_depth: Option<usize>,
    /// Snapshotter attribution hints for this service.
    #[config_schema(doc_default = "none")]
    pub tracking: Option<RawTracking>,
    /// Self-healing restart policy. See [`RawAutoRestart`]. Resolved as a
    /// whole block: a service that sets any `auto_restart` field replaces
    /// `[defaults.auto_restart]` entirely rather than merging field-by-field.
    #[config_schema(doc_default = "none")]
    pub auto_restart: Option<RawAutoRestart>,
}

/// `[service.tracking]` block. Optional per-service hints that adjust how
/// the snapshotter attributes observed VRAM/RSS to the service.
#[derive(Debug, Default, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawTracking {
    /// Cgroup v2 path (e.g. `/system.slice/ananke-comfyui.slice`) under
    /// which the service's actual workload pids live. Used by services
    /// whose workload runs in a container and is therefore reparented
    /// out of the daemon's process tree, so descendant-pid attribution
    /// can't reach it. Pids whose `/proc/<pid>/cgroup` path equals this
    /// value or sits inside its subtree are summed into the service's
    /// observed peak.
    #[config_schema(doc_default = "none")]
    pub cgroup_parent: Option<SmolStr>,
}

/// `[service.filters]` request-scrubbing rules applied before a request is
/// forwarded to the service.
#[derive(Debug, Default, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawFilters {
    /// Query parameters stripped from every proxied request.
    #[config_schema(doc_default = "none")]
    pub strip_params: Option<Vec<String>>,
    /// Query parameters injected (or overridden) on every proxied request.
    #[config_schema(doc_default = "none")]
    pub set_params: Option<BTreeMap<String, toml::Value>>,
}

/// `[service.devices]` block: placement mode and the GPU allow-list.
#[derive(Debug, Default, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawServiceDevices {
    /// Placement policy name from the global `[devices.placement]` table.
    #[serde(default)]
    pub placement: PlacementPolicy,
    /// GPU indices this service may be placed on.
    #[config_schema(doc_default = "all `[devices]` GPUs")]
    pub gpu_allow: Option<Vec<u32>>,
    /// Per-GPU overrides of the placement policy's reservation weights.
    #[config_schema(doc_default = "none")]
    pub placement_override: Option<BTreeMap<String, u64>>,
    /// Extra per-GPU VRAM (MiB) to keep free when placing *this* service, added
    /// on top of the global `[devices]` reserve. Lets a single model be packed
    /// more conservatively (headroom for KV growth, a co-resident service, or
    /// estimator slack) without bypassing the estimator.
    #[config_schema(effective_default = 0)]
    pub gpu_headroom_mb: Option<u64>,
    /// `--split-mode` for multi-GPU llama.cpp services: `"layer"` (default),
    /// `"row"`, or `"tensor"`.
    #[serde(default)]
    pub split: SplitMode,
    /// Optional per-GPU weights for the `--tensor-split` ratio in sharded
    /// (`row`/`tensor`) modes. One positive float per allowed GPU, in ascending
    /// GPU-id order. Unset keeps the historical equal `1,1,...` split.
    #[config_schema(doc_default = "none")]
    pub tensor_split_weights: Option<Vec<f32>>,
}

/// `[service.health]` block: HTTP readiness probe for the child.
#[derive(Debug, Default, Deserialize, Clone, ananke_config_schema::ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawHealth {
    /// URL the daemon probes to declare the service ready.
    #[config_schema(effective_default = "/v1/models")]
    pub http: Option<String>,
    /// How long a probe may take before it counts as failed.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_HEALTH_TIMEOUT_MS)]
    pub timeout: Option<String>,
    /// How often the probe runs while the service is up.
    #[config_schema(duration, effective_default = crate::docs::DEFAULT_HEALTH_PROBE_INTERVAL_MS)]
    pub probe_interval: Option<String>,
}

/// The config-schema registry for this module (see `ananke-config-schema`).
#[cfg(feature = "config-schema")]
pub const SCHEMA_TYPES: &[ananke_config_schema::ConfigSpecRef] = &[
    ananke_config_schema::ConfigSpecRef::Struct(SCHEMA_RAW_SERVICE_COMMON),
    ananke_config_schema::ConfigSpecRef::Struct(SCHEMA_RAW_TRACKING),
    ananke_config_schema::ConfigSpecRef::Struct(SCHEMA_RAW_FILTERS),
    ananke_config_schema::ConfigSpecRef::Struct(SCHEMA_RAW_SERVICE_DEVICES),
    ananke_config_schema::ConfigSpecRef::Struct(SCHEMA_RAW_HEALTH),
    // The plain enum vocabularies the common fields name.
    ananke_config_schema::ConfigSpecRef::Enum(ananke_api::shared::lifecycle::SCHEMA_LIFECYCLE),
    ananke_config_schema::ConfigSpecRef::Enum(ananke_api::shared::modality::SCHEMA_MODALITY),
    ananke_config_schema::ConfigSpecRef::Enum(crate::placement::SCHEMA_PLACEMENT_POLICY),
    ananke_config_schema::ConfigSpecRef::Enum(crate::placement::SCHEMA_SPLIT_MODE),
];
