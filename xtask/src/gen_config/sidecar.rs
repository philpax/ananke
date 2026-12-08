//! The hand-written residue the wire format cannot express: what the docs and
//! Nix options say about defaults, required-ness, duration types, and section
//! placement.
//!
//! Everything here is fail-closed. Each table is checked against the resolved
//! wire model by the generator: an entry naming a struct or field that does
//! not exist is a hard error, so a renamed or removed field cannot leave a
//! stale default silently behind. A new field with a validate-layer default
//! and no entry here renders "unset (daemon default)" rather than vanishing —
//! the residual hole the plan accepts over the old behaviour, where a missing
//! descriptor entry dropped the field from the docs entirely.

use std::fmt::Write as _;

use ananke_config::{defaults, docs};

/// Where a Default-column value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DefaultSource {
    /// Rendered verbatim; the sidecar supplies the exact cell content,
    /// backticks and all.
    Literal(&'static str),
    /// A constant read from `ananke_config` at runtime, rendered inside
    /// backticks via `Display`. Changing the constant changes the docs.
    Const(&'static str),
    /// A duration-in-milliseconds constant read at runtime, rendered through
    /// [`docs::fmt_duration_ms`] inside backticks.
    Duration(&'static str),
}

/// One Default-column cell: a source plus an optional "(or `[defaults]`
/// value)" suffix for fields that fall back to the `[defaults]` block.
#[derive(Debug, Clone, Copy)]
pub struct DocDefault {
    pub source: DefaultSource,
    pub inherits_defaults: bool,
}

impl DocDefault {
    pub const fn literal(s: &'static str) -> Self {
        Self {
            source: DefaultSource::Literal(s),
            inherits_defaults: false,
        }
    }

    pub const fn const_(name: &'static str) -> Self {
        Self {
            source: DefaultSource::Const(name),
            inherits_defaults: false,
        }
    }

    pub const fn duration(name: &'static str) -> Self {
        Self {
            source: DefaultSource::Duration(name),
            inherits_defaults: false,
        }
    }

    pub const fn inheriting(default: Self) -> Self {
        Self {
            inherits_defaults: true,
            ..default
        }
    }
}

/// Option fields the validate layer mandates even though the wire type is
/// optional: `(struct, field, rendered Default cell)`. An entry naming a field
/// that is not in the wire model is a generator error.
pub const VALIDATION_REQUIRED: &[(&str, &str, &str)] = &[
    ("RawServiceCommon", "name", "*required*"),
    ("RawServiceCommon", "port", "*required*"),
    ("RawLlamaCppService", "model", "*required*"),
    ("RawCommandService", "command", "*required*"),
    ("RawContainerConfig", "image", "*required*"),
    ("RawAllocation", "mode", "*required* (command only)"),
];

/// serde `default = "<fn>"` function name → value. Constant values are read
/// from `ananke_config` at runtime; literals are inlined. A field referencing
/// a function name absent here is a generator error.
pub const SERDE_FN_DEFAULTS: &[(&str, DefaultSource)] = &[
    (
        "default_management_listen",
        DefaultSource::Const("MANAGEMENT_LISTEN"),
    ),
    ("default_shutdown_timeout", DefaultSource::Literal("`120s`")),
    ("default_true", DefaultSource::Literal("`true`")),
    ("default_host_ip", DefaultSource::Literal("`127.0.0.1`")),
    ("default_protocol", DefaultSource::Literal("`tcp`")),
];

/// Validate-layer and engraved effective defaults: `(struct, field, default)`.
/// These are the values the daemon applies when a field is omitted but which
/// the wire format cannot express (no serde default to read). Derived-by-hand
/// on purpose: the validate layer engraves them, and guessing wrong is worse
/// than an explicit table.
pub const VALIDATE_DEFAULTS: &[(&str, &str, DocDefault)] = &[
    // [daemon]
    (
        "DaemonConfig",
        "data_dir",
        DocDefault::literal("`$XDG_DATA_HOME/ananke` (or `~/.local/share/ananke`)"),
    ),
    (
        "DaemonConfig",
        "private_port_start",
        DocDefault::const_("DEFAULT_PRIVATE_PORT_START"),
    ),
    (
        "DaemonConfig",
        "private_port_end",
        DocDefault::const_("DEFAULT_PRIVATE_PORT_END"),
    ),
    (
        "DaemonConfig",
        "llama_server",
        DocDefault::literal("`llama-server` (from `$PATH`)"),
    ),
    // [openai_api]
    (
        "OpenAiApiConfig",
        "listen",
        DocDefault::const_("OPENAI_LISTEN"),
    ),
    ("OpenAiApiConfig", "enabled", DocDefault::literal("`true`")),
    (
        "OpenAiApiConfig",
        "max_request_duration",
        DocDefault::duration("DEFAULT_MAX_REQUEST_DURATION_MS"),
    ),
    (
        "OpenAiApiConfig",
        "max_body_mb",
        DocDefault::const_("DEFAULT_OPENAI_MAX_BODY_MB"),
    ),
    // [defaults]
    (
        "DefaultsConfig",
        "idle_timeout",
        DocDefault::duration("DEFAULT_IDLE_TIMEOUT_MS"),
    ),
    (
        "DefaultsConfig",
        "priority",
        DocDefault::const_("DEFAULT_SERVICE_PRIORITY"),
    ),
    (
        "DefaultsConfig",
        "start_queue_depth",
        DocDefault::const_("DEFAULT_START_QUEUE_DEPTH"),
    ),
    (
        "DefaultsConfig",
        "auto_restart",
        DocDefault::literal("none"),
    ),
    // [devices]
    (
        "DevicesConfig",
        "gpu_ids",
        DocDefault::literal("all visible GPUs"),
    ),
    (
        "DevicesConfig",
        "default_gpu_reserved_mb",
        DocDefault::literal("`0`"),
    ),
    (
        "DevicesConfig",
        "gpu_reserved_mb",
        DocDefault::literal("empty"),
    ),
    ("CpuConfig", "reserved_gb", DocDefault::literal("`0`")),
    // service common
    (
        "RawServiceCommon",
        "lifecycle",
        DocDefault::literal("`\"on_demand\"`"),
    ),
    (
        "RawServiceCommon",
        "priority",
        DocDefault::inheriting(DocDefault::const_("DEFAULT_SERVICE_PRIORITY")),
    ),
    (
        "RawServiceCommon",
        "idle_timeout",
        DocDefault::inheriting(DocDefault::duration("DEFAULT_IDLE_TIMEOUT_MS")),
    ),
    (
        "RawServiceCommon",
        "description",
        DocDefault::literal("none"),
    ),
    (
        "RawServiceCommon",
        "modality",
        DocDefault::literal("`\"chat\"`"),
    ),
    (
        "RawServiceCommon",
        "extra_args",
        DocDefault::literal("none"),
    ),
    (
        "RawServiceCommon",
        "extra_args_append",
        DocDefault::literal("none"),
    ),
    ("RawServiceCommon", "env", DocDefault::literal("none")),
    (
        "RawServiceCommon",
        "env_inherit",
        DocDefault::literal("`true`"),
    ),
    (
        "RawServiceCommon",
        "drain_timeout",
        DocDefault::duration("DEFAULT_DRAIN_TIMEOUT_MS"),
    ),
    (
        "RawServiceCommon",
        "stop_grace",
        DocDefault::duration("DEFAULT_STOP_GRACE_MS"),
    ),
    (
        "RawServiceCommon",
        "extended_stream_drain",
        DocDefault::duration("DEFAULT_EXTENDED_STREAM_DRAIN_MS"),
    ),
    (
        "RawServiceCommon",
        "max_request_duration",
        DocDefault::duration("DEFAULT_MAX_REQUEST_DURATION_MS"),
    ),
    (
        "RawServiceCommon",
        "start_queue_depth",
        DocDefault::inheriting(DocDefault::const_("DEFAULT_START_QUEUE_DEPTH")),
    ),
    ("RawServiceCommon", "extends", DocDefault::literal("none")),
    (
        "RawServiceCommon",
        "migrate_from",
        DocDefault::literal("none"),
    ),
    ("RawServiceCommon", "filters", DocDefault::literal("none")),
    ("RawServiceCommon", "metadata", DocDefault::literal("none")),
    ("RawServiceCommon", "devices", DocDefault::literal("none")),
    ("RawServiceCommon", "health", DocDefault::literal("none")),
    ("RawServiceCommon", "tracking", DocDefault::literal("none")),
    (
        "RawServiceCommon",
        "auto_restart",
        DocDefault::literal("none"),
    ),
    // service devices
    (
        "RawServiceDevices",
        "placement",
        DocDefault::literal("`\"gpu-only\"`"),
    ),
    (
        "RawServiceDevices",
        "gpu_allow",
        DocDefault::literal("all `[devices]` GPUs"),
    ),
    (
        "RawServiceDevices",
        "gpu_headroom_mb",
        DocDefault::literal("`0`"),
    ),
    (
        "RawServiceDevices",
        "placement_override",
        DocDefault::literal("none"),
    ),
    (
        "RawServiceDevices",
        "split",
        DocDefault::literal("`\"layer\"`"),
    ),
    (
        "RawServiceDevices",
        "tensor_split_weights",
        DocDefault::literal("none"),
    ),
    // service health
    ("RawHealth", "http", DocDefault::literal("`/v1/models`")),
    (
        "RawHealth",
        "timeout",
        DocDefault::duration("DEFAULT_HEALTH_TIMEOUT_MS"),
    ),
    (
        "RawHealth",
        "probe_interval",
        DocDefault::duration("DEFAULT_HEALTH_PROBE_INTERVAL_MS"),
    ),
    // service allocation
    ("RawAllocation", "reserve_gb", DocDefault::literal("none")),
    (
        "RawAllocation",
        "min_reserve_gb",
        DocDefault::literal("none"),
    ),
    (
        "RawAllocation",
        "max_reserve_gb",
        DocDefault::literal("none"),
    ),
    (
        "RawAllocation",
        "min_borrower_runtime",
        DocDefault::duration("DEFAULT_MIN_BORROWER_RUNTIME_MS"),
    ),
    // service filters
    ("RawFilters", "strip_params", DocDefault::literal("none")),
    ("RawFilters", "set_params", DocDefault::literal("none")),
    // service tracking
    ("RawTracking", "cgroup_parent", DocDefault::literal("none")),
    // auto-restart
    (
        "RawAutoRestart",
        "error_rate",
        DocDefault::literal("on, with the defaults below"),
    ),
    ("RawAutoRestart", "periodic", DocDefault::literal("off")),
    (
        "RawAutoRestart",
        "ttft_stall",
        DocDefault::literal("on, with the defaults below"),
    ),
    (
        "RawAutoRestart",
        "generation_stall",
        DocDefault::literal("on for `llama-cpp` services, off for `command` services"),
    ),
    (
        "RawAutoRestart",
        "spec_collapse",
        DocDefault::literal("on for `llama-cpp` services, off for `command` services"),
    ),
    (
        "RawAutoRestart",
        "min_uptime",
        DocDefault::duration("DEFAULT_AUTO_RESTART_MIN_UPTIME_MS"),
    ),
    (
        "RawAutoRestart",
        "max_restarts",
        DocDefault::const_("DEFAULT_AUTO_RESTART_MAX_RESTARTS"),
    ),
    (
        "RawAutoRestart",
        "flap_window",
        DocDefault::duration("DEFAULT_AUTO_RESTART_FLAP_WINDOW_MS"),
    ),
    (
        "RawErrorRateSettings",
        "window",
        DocDefault::duration("DEFAULT_AUTO_RESTART_WINDOW_MS"),
    ),
    (
        "RawErrorRateSettings",
        "max_error_rate",
        DocDefault::const_("DEFAULT_AUTO_RESTART_MAX_ERROR_RATE"),
    ),
    (
        "RawErrorRateSettings",
        "min_requests",
        DocDefault::const_("DEFAULT_AUTO_RESTART_MIN_REQUESTS"),
    ),
    (
        "RawErrorRateSettings",
        "poll_interval",
        DocDefault::duration("DEFAULT_AUTO_RESTART_POLL_INTERVAL_MS"),
    ),
    (
        "RawErrorRateSettings",
        "error_statuses",
        DocDefault::literal("`5xx`"),
    ),
    (
        "RawPeriodicSettings",
        "interval",
        DocDefault::literal("required"),
    ),
    (
        "RawPeriodicSettings",
        "mode",
        DocDefault::literal("`on-request`"),
    ),
    (
        "RawTtftStallSettings",
        "timeout",
        DocDefault::duration("DEFAULT_AUTO_RESTART_TTFT_STALL_MS"),
    ),
    (
        "RawGenerationStallSettings",
        "timeout",
        DocDefault::duration("DEFAULT_AUTO_RESTART_GENERATION_STALL_MS"),
    ),
    (
        "RawGenerationStallSettings",
        "poll_interval",
        DocDefault::duration("DEFAULT_AUTO_RESTART_GENERATION_STALL_POLL_MS"),
    ),
    (
        "RawSpecCollapseSettings",
        "window",
        DocDefault::duration("DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_WINDOW_MS"),
    ),
    (
        "RawSpecCollapseSettings",
        "min_draft_tokens",
        DocDefault::const_("DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_MIN_DRAFT_TOKENS"),
    ),
    (
        "RawSpecCollapseSettings",
        "poll_interval",
        DocDefault::duration("DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_POLL_MS"),
    ),
    // llama-cpp
    ("RawLlamaCppService", "mmproj", DocDefault::literal("none")),
    (
        "RawLlamaCppService",
        "context",
        DocDefault::literal("`4096` (estimator default)"),
    ),
    (
        "RawLlamaCppService",
        "n_gpu_layers",
        DocDefault::literal("`-1`"),
    ),
    (
        "RawLlamaCppService",
        "expert_offload",
        DocDefault::literal("`\"off\"`"),
    ),
    (
        "RawLlamaCppService",
        "runtime",
        DocDefault::literal("mainline llama.cpp"),
    ),
    (
        "RawLlamaCppService",
        "flash_attn",
        DocDefault::literal("`false`"),
    ),
    (
        "RawLlamaCppService",
        "cache_type_k",
        DocDefault::literal("`f16`"),
    ),
    (
        "RawLlamaCppService",
        "cache_type_v",
        DocDefault::literal("`f16`"),
    ),
    ("RawLlamaCppService", "mmap", DocDefault::literal("`true`")),
    (
        "RawLlamaCppService",
        "mlock",
        DocDefault::literal("`false`"),
    ),
    ("RawLlamaCppService", "parallel", DocDefault::literal("`1`")),
    (
        "RawLlamaCppService",
        "spec_type",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "spec_draft_n_max",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "draft_model",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "kv_unified",
        DocDefault::literal("`false`"),
    ),
    (
        "RawLlamaCppService",
        "cache_idle_slots",
        DocDefault::literal("`true`"),
    ),
    (
        "RawLlamaCppService",
        "cache_ram_mb",
        DocDefault::literal("`8192`"),
    ),
    (
        "RawLlamaCppService",
        "metrics",
        DocDefault::literal(
            "`false`, but auto-enabled while the `generation_stall` watchdog is on",
        ),
    ),
    (
        "RawLlamaCppService",
        "slots",
        DocDefault::literal("`false`"),
    ),
    (
        "RawLlamaCppService",
        "batch_size",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "ubatch_size",
        DocDefault::literal("none"),
    ),
    ("RawLlamaCppService", "threads", DocDefault::literal("none")),
    (
        "RawLlamaCppService",
        "threads_batch",
        DocDefault::literal("none"),
    ),
    ("RawLlamaCppService", "numa", DocDefault::literal("none")),
    (
        "RawLlamaCppService",
        "jinja",
        DocDefault::literal("`false`"),
    ),
    (
        "RawLlamaCppService",
        "chat_template_file",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "override_tensor",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "sampling",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "estimation",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "llama_server",
        DocDefault::literal("daemon's `llama_server` or `$PATH`"),
    ),
    (
        "RawLlamaCppService",
        "launcher",
        DocDefault::literal("none"),
    ),
    (
        "RawLlamaCppService",
        "container",
        DocDefault::literal("none"),
    ),
    ("RawIkSettings", "mla", DocDefault::literal("none")),
    ("RawIkSettings", "dsa", DocDefault::literal("none")),
    (
        "RawIkSettings",
        "attn_max_batch",
        DocDefault::literal("none"),
    ),
    (
        "RawIkSettings",
        "runtime_repack",
        DocDefault::literal("none"),
    ),
    (
        "EstimationConfig",
        "compute_buffer_mb",
        DocDefault::literal("none"),
    ),
    (
        "EstimationConfig",
        "safety_factor",
        DocDefault::literal("none"),
    ),
    ("SamplingConfig", "temperature", DocDefault::literal("none")),
    ("SamplingConfig", "top_p", DocDefault::literal("none")),
    ("SamplingConfig", "top_k", DocDefault::literal("none")),
    ("SamplingConfig", "min_p", DocDefault::literal("none")),
    (
        "SamplingConfig",
        "repeat_penalty",
        DocDefault::literal("none"),
    ),
    // command
    ("RawCommandService", "workdir", DocDefault::literal("none")),
    (
        "RawCommandService",
        "allocation",
        DocDefault::literal("none"),
    ),
    (
        "RawCommandService",
        "private_port",
        DocDefault::literal("auto-assigned"),
    ),
    (
        "RawCommandService",
        "shutdown_command",
        DocDefault::literal("none"),
    ),
    (
        "RawCommandService",
        "openai_proxy",
        DocDefault::literal("none"),
    ),
    (
        "RawCommandService",
        "container",
        DocDefault::literal("none"),
    ),
    (
        "RawOpenAiProxy",
        "upstream_model",
        DocDefault::literal("none"),
    ),
    // container
    (
        "RawContainerConfig",
        "runtime",
        DocDefault::literal("`docker`"),
    ),
    (
        "RawContainerConfig",
        "runtime_executable",
        DocDefault::literal("the runtime name"),
    ),
    (
        "RawContainerConfig",
        "entrypoint",
        DocDefault::literal("the image's own"),
    ),
    (
        "RawContainerConfig",
        "workdir",
        DocDefault::literal("the image's own"),
    ),
    (
        "RawContainerConfig",
        "network",
        DocDefault::literal("`bridge`"),
    ),
    (
        "RawContainerConfig",
        "container_port",
        DocDefault::literal("*required in bridge mode*"),
    ),
    (
        "RawContainerConfig",
        "ipc",
        DocDefault::literal("`private`"),
    ),
    (
        "RawContainerConfig",
        "gpu_device",
        DocDefault::literal("none"),
    ),
    ("RawContainerConfig", "env", DocDefault::literal("none")),
    (
        "RawContainerConfig",
        "env_passthrough",
        DocDefault::literal("none"),
    ),
    ("RawContainerConfig", "labels", DocDefault::literal("none")),
    ("RawContainerConfig", "mounts", DocDefault::literal("none")),
    (
        "RawContainerConfig",
        "extra_publications",
        DocDefault::literal("none"),
    ),
    ("RawContainerMount", "selinux", DocDefault::literal("none")),
];

/// Fields whose Type column reads "duration string" rather than the mechanical
/// "string": the wire format is `Option<String>` for all of them and cannot
/// distinguish a duration from an arbitrary string.
pub const DURATION_OVERRIDES: &[(&str, &str)] = &[
    ("DaemonConfig", "shutdown_timeout"),
    ("OpenAiApiConfig", "max_request_duration"),
    ("DefaultsConfig", "idle_timeout"),
    ("RawServiceCommon", "idle_timeout"),
    ("RawServiceCommon", "drain_timeout"),
    ("RawServiceCommon", "stop_grace"),
    ("RawServiceCommon", "extended_stream_drain"),
    ("RawServiceCommon", "max_request_duration"),
    ("RawHealth", "timeout"),
    ("RawHealth", "probe_interval"),
    ("RawAllocation", "min_borrower_runtime"),
    ("RawAutoRestart", "min_uptime"),
    ("RawAutoRestart", "flap_window"),
    ("RawErrorRateSettings", "window"),
    ("RawErrorRateSettings", "poll_interval"),
    ("RawPeriodicSettings", "interval"),
    ("RawTtftStallSettings", "timeout"),
    ("RawGenerationStallSettings", "timeout"),
    ("RawGenerationStallSettings", "poll_interval"),
    ("RawSpecCollapseSettings", "window"),
    ("RawSpecCollapseSettings", "poll_interval"),
];

/// The docs section each wire struct's table lands in. A reachable struct with
/// no entry here (and not a known skip) is a generator error, forcing a
/// conscious choice about where its fields are documented.
pub const SECTIONS: &[(&str, &str)] = &[
    ("DaemonConfig", "daemon"),
    ("OpenAiApiConfig", "openai_api"),
    ("DefaultsConfig", "defaults"),
    ("DevicesConfig", "devices"),
    ("CpuConfig", "devices"),
    ("RawServiceCommon", "service_common"),
    ("RawServiceDevices", "service_devices"),
    ("RawHealth", "service_health"),
    ("RawAllocation", "service_allocation"),
    ("RawFilters", "service_filters"),
    ("RawTracking", "service_tracking"),
    ("RawAutoRestart", "service_auto_restart"),
    ("RawErrorRateSettings", "service_auto_restart_error_rate"),
    ("RawPeriodicSettings", "service_auto_restart_periodic"),
    ("RawTtftStallSettings", "service_auto_restart_ttft_stall"),
    (
        "RawGenerationStallSettings",
        "service_auto_restart_generation_stall",
    ),
    (
        "RawSpecCollapseSettings",
        "service_auto_restart_spec_collapse",
    ),
    ("RawLlamaCppService", "llama_cpp"),
    ("RawRuntime", "llama_cpp_runtime"),
    ("RawIkSettings", "llama_cpp_runtime"),
    ("EstimationConfig", "llama_cpp_estimation"),
    ("SamplingConfig", "llama_cpp_sampling"),
    ("RawCommandService", "command"),
    ("RawOpenAiProxy", "openai_proxy"),
    ("RawContainerConfig", "container"),
    ("RawContainerMount", "container_mounts"),
    ("RawPortPublication", "container_extra_publications"),
];

/// Structs the section table intentionally does not cover: the root (whose
/// fields are the section structure itself) and the template-tagged service
/// enum (whose `template` tag row lands in `service_common`, and whose variant
/// payloads are documented under their own sections).
pub const SECTION_SKIP_STRUCTS: &[&str] = &["RawConfig", "RawService"];

/// Resolve a `DEFAULT_*` or `defaults::*` constant to its rendered value. The
/// match is exhaustive over the constants the sidecar references; an unknown
/// name is a generator error rather than a silent empty.
pub fn resolve_const(name: &str) -> Option<String> {
    let value = match name {
        "DEFAULT_PRIVATE_PORT_START" => docs::DEFAULT_PRIVATE_PORT_START.to_string(),
        "DEFAULT_PRIVATE_PORT_END" => docs::DEFAULT_PRIVATE_PORT_END.to_string(),
        "DEFAULT_OPENAI_MAX_BODY_MB" => docs::DEFAULT_OPENAI_MAX_BODY_MB.to_string(),
        "DEFAULT_SERVICE_PRIORITY" => docs::DEFAULT_SERVICE_PRIORITY.to_string(),
        "DEFAULT_START_QUEUE_DEPTH" => docs::DEFAULT_START_QUEUE_DEPTH.to_string(),
        "DEFAULT_AUTO_RESTART_MAX_ERROR_RATE" => {
            docs::DEFAULT_AUTO_RESTART_MAX_ERROR_RATE.to_string()
        }
        "DEFAULT_AUTO_RESTART_MIN_REQUESTS" => docs::DEFAULT_AUTO_RESTART_MIN_REQUESTS.to_string(),
        "DEFAULT_AUTO_RESTART_MAX_RESTARTS" => docs::DEFAULT_AUTO_RESTART_MAX_RESTARTS.to_string(),
        "DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_MIN_DRAFT_TOKENS" => {
            docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_MIN_DRAFT_TOKENS.to_string()
        }
        "MANAGEMENT_LISTEN" => defaults::MANAGEMENT_LISTEN.to_string(),
        "OPENAI_LISTEN" => defaults::OPENAI_LISTEN.to_string(),
        _ => return None,
    };
    Some(value)
}

/// Resolve a duration-in-milliseconds constant for [`docs::fmt_duration_ms`].
pub fn resolve_duration_ms(name: &str) -> Option<u64> {
    let ms = match name {
        "DEFAULT_IDLE_TIMEOUT_MS" => docs::DEFAULT_IDLE_TIMEOUT_MS,
        "DEFAULT_HEALTH_PROBE_INTERVAL_MS" => docs::DEFAULT_HEALTH_PROBE_INTERVAL_MS,
        "DEFAULT_HEALTH_TIMEOUT_MS" => docs::DEFAULT_HEALTH_TIMEOUT_MS,
        "DEFAULT_DRAIN_TIMEOUT_MS" => docs::DEFAULT_DRAIN_TIMEOUT_MS,
        "DEFAULT_STOP_GRACE_MS" => docs::DEFAULT_STOP_GRACE_MS,
        "DEFAULT_EXTENDED_STREAM_DRAIN_MS" => docs::DEFAULT_EXTENDED_STREAM_DRAIN_MS,
        "DEFAULT_MAX_REQUEST_DURATION_MS" => docs::DEFAULT_MAX_REQUEST_DURATION_MS,
        "DEFAULT_MIN_BORROWER_RUNTIME_MS" => docs::DEFAULT_MIN_BORROWER_RUNTIME_MS,
        "DEFAULT_AUTO_RESTART_WINDOW_MS" => docs::DEFAULT_AUTO_RESTART_WINDOW_MS,
        "DEFAULT_AUTO_RESTART_POLL_INTERVAL_MS" => docs::DEFAULT_AUTO_RESTART_POLL_INTERVAL_MS,
        "DEFAULT_AUTO_RESTART_MIN_UPTIME_MS" => docs::DEFAULT_AUTO_RESTART_MIN_UPTIME_MS,
        "DEFAULT_AUTO_RESTART_FLAP_WINDOW_MS" => docs::DEFAULT_AUTO_RESTART_FLAP_WINDOW_MS,
        "DEFAULT_AUTO_RESTART_TTFT_STALL_MS" => docs::DEFAULT_AUTO_RESTART_TTFT_STALL_MS,
        "DEFAULT_AUTO_RESTART_GENERATION_STALL_MS" => {
            docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_MS
        }
        "DEFAULT_AUTO_RESTART_GENERATION_STALL_POLL_MS" => {
            docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_POLL_MS
        }
        "DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_WINDOW_MS" => {
            docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_WINDOW_MS
        }
        "DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_POLL_MS" => {
            docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_POLL_MS
        }
        _ => return None,
    };
    Some(ms)
}

/// Render a [`DocDefault`] to its Default-column cell, resolving constants
/// against `ananke_config`. An unresolvable constant is a hard error.
pub fn render_default(default: &DocDefault) -> Result<String, String> {
    let base = match default.source {
        DefaultSource::Literal(s) => s.to_string(),
        DefaultSource::Const(name) => match resolve_const(name) {
            Some(value) => format!("`{value}`"),
            None => return Err(format!("unknown default constant `{name}`")),
        },
        DefaultSource::Duration(name) => match resolve_duration_ms(name) {
            Some(ms) => format!("`{}`", docs::fmt_duration_ms(ms)),
            None => return Err(format!("unknown duration constant `{name}`")),
        },
    };
    if default.inherits_defaults {
        let mut out = base;
        write!(out, " (or `[defaults]` value)").unwrap();
        return Ok(out);
    }
    Ok(base)
}

/// Look up a serde-default function's value, or `None` when the name is not
/// in [`SERDE_FN_DEFAULTS`].
pub fn serde_fn_default(name: &str) -> Option<DefaultSource> {
    SERDE_FN_DEFAULTS
        .iter()
        .find(|(fn_name, _)| *fn_name == name)
        .map(|(_, source)| *source)
}

/// Look up a validation-required render for `(struct, field)`.
pub fn validation_required(struct_name: &str, field: &str) -> Option<&'static str> {
    VALIDATION_REQUIRED
        .iter()
        .find(|(s, f, _)| *s == struct_name && *f == field)
        .map(|(_, _, render)| *render)
}

/// Look up a validate-layer default for `(struct, field)`.
pub fn validate_default(struct_name: &str, field: &str) -> Option<DocDefault> {
    VALIDATE_DEFAULTS
        .iter()
        .find(|(s, f, _)| *s == struct_name && *f == field)
        .map(|(_, _, d)| *d)
}

/// True when `(struct, field)` renders as a duration string.
pub fn is_duration(struct_name: &str, field: &str) -> bool {
    DURATION_OVERRIDES
        .iter()
        .any(|(s, f)| *s == struct_name && *f == field)
}

/// The docs section a wire struct lands in, or `None`.
pub fn section_of(struct_name: &str) -> Option<&'static str> {
    SECTIONS
        .iter()
        .find(|(s, _)| *s == struct_name)
        .map(|(_, id)| *id)
}
