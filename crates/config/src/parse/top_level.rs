//! Whole-config sections: `[daemon]`, `[devices]`, `[openai_api]`,
//! `[defaults]`, and the top-level `RawConfig` that ties them together.

use std::{collections::BTreeMap, path::PathBuf};

use ananke_config_schema::ConfigSchema;
use serde::Deserialize;
use smol_str::SmolStr;

use crate::parse::{RawAutoRestart, RawService};

/// The `[allocation]` block: how the allocator reserves memory for a
/// service, either statically or with a dynamic balloon range.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawAllocation {
    /// `"static"` or `"dynamic"`. A `llama-cpp` service has no `allocation`
    /// block, because the estimator sizes it.
    #[config_schema(doc_default = "*required*")]
    pub mode: Option<SmolStr>,
    /// `static` only. Memory to reserve, in GiB — host RAM for a cpu-only service,
    /// VRAM otherwise. Required for `static`. Accepted as `vram_gb` for pre-rename
    /// configs.
    #[serde(alias = "vram_gb")]
    pub reserve_gb: Option<f32>,
    /// `dynamic` only. Minimum reservation in GiB. Required for `dynamic`. Accepted
    /// as `min_vram_gb` for pre-rename configs.
    #[serde(alias = "min_vram_gb")]
    pub min_reserve_gb: Option<f32>,
    /// `dynamic` only. Maximum reservation in GiB. Required for `dynamic`; must be
    /// > `min_reserve_gb`. Accepted as `max_vram_gb` for pre-rename configs.
    #[serde(alias = "max_vram_gb")]
    pub max_reserve_gb: Option<f32>,
    /// `dynamic` only. Balloon resolver grace period: minimum runtime a borrower
    /// must accumulate before it may be fast-killed.
    #[config_schema(duration, default = crate::docs::DEFAULT_MIN_BORROWER_RUNTIME_MS)]
    pub min_borrower_runtime: Option<String>,
}

/// Top-level config file shape: one `[daemon]`, `[devices]`,
/// `[openai_api]`, and `[defaults]` section plus a `[[service]]` list.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct RawConfig {
    /// The `[daemon]` block.
    #[serde(default)]
    pub daemon: DaemonConfig,
    /// The `[devices]` block.
    #[serde(default)]
    pub devices: DevicesConfig,
    /// The `[openai_api]` block.
    #[serde(default)]
    pub openai_api: OpenAiApiConfig,
    /// The `[defaults]` block.
    #[serde(default)]
    pub defaults: DefaultsConfig,
    /// The `[[service]]` list.
    #[serde(default, rename = "service")]
    pub services: Vec<RawService>,
}

/// The `[daemon]` block: management endpoint, data dir, and process policy.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct DaemonConfig {
    /// Bind address for the management API. Non-loopback requires
    /// `allow_external_management = true`.
    #[serde(default = "default_management_listen")]
    pub management_listen: String,
    /// Directory for the SQLite database and runtime state. Before starting a
    /// second daemon from a copy of it, read "Copying or moving the data
    /// directory" in `docs/configuration.md`.
    #[config_schema(doc_default = "`$XDG_DATA_HOME/ananke` (or `~/.local/share/ananke`)")]
    pub data_dir: Option<PathBuf>,
    /// Max time to wait for services to drain on daemon shutdown.
    #[serde(default = "default_shutdown_timeout")]
    #[config_schema(duration)]
    pub shutdown_timeout: String,
    /// How long a persistent service that was unloaded waits, after the last
    /// on-demand service has unloaded, before it is loaded again on its own (see
    /// [Lifecycle](#lifecycle)). `"0s"` loads it as soon as there is room.
    #[config_schema(duration, default = crate::docs::DEFAULT_PERSISTENT_RETURN_DELAY_MS)]
    pub persistent_return_delay: Option<String>,
    /// Must be `true` when `management_listen` is non-loopback. The management API
    /// is unauthenticated, so only set this on a trusted network.
    #[serde(default)]
    pub allow_external_management: bool,
    /// Bind per-service reverse proxies on `0.0.0.0` instead of `127.0.0.1`.
    /// Controls only the per-service proxies, not the OpenAI multiplexer (which
    /// honours `openai_api.listen`).
    #[serde(default)]
    pub allow_external_services: bool,
    /// Inclusive lower bound of the loopback port range handed to llama-server
    /// children for their private listener. Services get their ports in config
    /// order at boot, and each then keeps its own across reloads.
    #[config_schema(default = crate::docs::DEFAULT_PRIVATE_PORT_START)]
    pub private_port_start: Option<u16>,
    /// Inclusive upper bound of the private-listener port range. Override when
    /// another process occupies the default window. After a reload that changes the
    /// range, a service whose port is outside it gets another at its next start.
    #[config_schema(default = crate::docs::DEFAULT_PRIVATE_PORT_END)]
    pub private_port_end: Option<u16>,
    /// Default llama-server executable for every llama-cpp service. Overridable
    /// per-service.
    #[config_schema(doc_default = "`llama-server` (from `$PATH`)")]
    pub llama_server: Option<PathBuf>,
}

fn default_management_listen() -> String {
    crate::defaults::MANAGEMENT_LISTEN.into()
}

fn default_shutdown_timeout() -> String {
    "120s".into()
}

/// The `[devices]` block: GPU allow-list and global reserved memory.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct DevicesConfig {
    /// Only probe these GPUs.
    #[serde(default)]
    #[config_schema(doc_default = "all visible GPUs")]
    pub gpu_ids: Option<Vec<u32>>,
    /// Per-GPU VRAM reserve (MiB), keyed by GPU id string.
    #[serde(default)]
    #[config_schema(doc_default = "empty")]
    pub gpu_reserved_mb: BTreeMap<String, u64>,
    /// VRAM (MiB) kept free on every GPU that lacks a `gpu_reserved_mb` entry. The
    /// memory the driver reserves for itself is already excluded from a GPU's
    /// capacity, so this does not need to allow for it.
    #[serde(default)]
    #[config_schema(default = 0)]
    pub default_gpu_reserved_mb: Option<u64>,
    /// Host RAM settings.
    #[serde(default)]
    pub cpu: CpuConfig,
}

/// The `[devices.cpu]` block: host-RAM capacity bookkeeping.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct CpuConfig {
    /// Host RAM (GiB) the daemon keeps free. Bounds how much expert weight a hybrid
    /// MoE service may offload to the CPU; a placement that would exceed it is
    /// rejected.
    #[serde(default)]
    #[config_schema(default = 0)]
    pub reserved_gb: Option<u64>,
}

/// The `[openai_api]` block: the multiplexed OpenAI-compatible endpoint.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenAiApiConfig {
    /// Bind address for the OpenAI-compatible API.
    #[config_schema(default = crate::defaults::OPENAI_LISTEN)]
    pub listen: Option<String>,
    /// Set to `false` to disable the OpenAI API entirely.
    #[serde(default)]
    #[config_schema(default = true)]
    pub enabled: Option<bool>,
    /// Max wall-clock duration per proxied request, for services that do not set
    /// their own.
    #[config_schema(duration, default = crate::docs::DEFAULT_MAX_REQUEST_DURATION_MS)]
    pub max_request_duration: Option<String>,
    /// Allow cross-origin requests from browsers. Set to `false` to block
    /// browser-based access.
    #[config_schema(default = true)]
    pub allow_cors: Option<bool>,
    /// Max request body size in MiB. Raise for large or many images (vision
    /// payloads are base64-encoded).
    #[config_schema(default = crate::docs::DEFAULT_OPENAI_MAX_BODY_MB)]
    pub max_body_mb: Option<u64>,
}

/// Fleet-wide defaults inherited by services that omit a field.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields)]
pub struct DefaultsConfig {
    /// Default `idle_timeout` for on-demand services, or `"never"`.
    #[config_schema(duration, default = crate::docs::DEFAULT_IDLE_TIMEOUT_MS)]
    pub idle_timeout: Option<String>,
    /// Default eviction priority (higher wins eviction contests).
    #[config_schema(default = crate::docs::DEFAULT_SERVICE_PRIORITY)]
    pub priority: Option<u8>,
    /// Default concurrency cap on pending start requests waiting for the same
    /// supervisor before they are rejected with `QueueFull`.
    #[config_schema(default = crate::docs::DEFAULT_START_QUEUE_DEPTH as u32)]
    pub start_queue_depth: Option<u32>,
    /// Default [auto-restart](#auto-restart) policy, for services without an
    /// `auto_restart` block of their own.
    pub auto_restart: Option<RawAutoRestart>,
}
