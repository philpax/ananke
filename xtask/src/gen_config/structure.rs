//! The presentation skeleton: where each wire type's table lands in the
//! guide. This is presentation, not schema knowledge — the defaults,
//! required-ness, and duration facts that used to live beside it now live
//! on the parse types as `#[config_schema(...)]` metadata.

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
/// fields are the section structure itself), the template-tagged service
/// enum (whose `template` tag row lands in `service_common`, and whose variant
/// payloads are documented under their own sections), the untagged
/// expert-offload enum (rendered inline in its field's Type cell), and the
/// plain string-spelled enums (`Lifecycle`, `Modality`, `PlacementPolicy`,
/// `SplitMode`), likewise rendered inline as a field's string type.
pub const SECTION_SKIP_STRUCTS: &[&str] = &[
    "RawConfig",
    "RawService",
    "RawExpertOffload",
    "Lifecycle",
    "Modality",
    "PlacementPolicy",
    "SplitMode",
];

/// The docs section a wire struct lands in, or `None`.
pub fn section_of(struct_name: &str) -> Option<&'static str> {
    SECTIONS
        .iter()
        .find(|(s, _)| *s == struct_name)
        .map(|(_, id)| *id)
}
