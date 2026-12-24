//! The `llama-cpp` template variant: `RawLlamaCppService` and its nested
//! runtime, expert-offload, estimation, and sampling tables.

use std::path::PathBuf;

use ananke_config_schema::ConfigSchema;
use serde::Deserialize;
use smol_str::SmolStr;

use crate::parse::{RawContainerConfig, RawServiceCommon};

/// A raw `llama-cpp`-template service: model, runtime, and serving knobs.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawLlamaCppService {
    /// Fields shared with every template variant, flattened at top level.
    #[serde(flatten)]
    pub common: RawServiceCommon,
    /// Serving runtime, tagged by `kind`: `{ kind = "ik-llama", mla = 1, dsa =
    /// true, attn_max_batch = 512, runtime_repack = false }` selects the
    /// ik_llama.cpp fork and its options (`-mla`, `-dsa -fidx`, `-amb`, `-rtr`).
    /// Absent means mainline. `dsa` requires f16 KV. Point `llama_server` at a
    /// matching binary. ik services use ik's `--spec-type` dialect
    /// (`"mtp:n_max=4,p_min=0.5"`).
    #[config_schema(doc_default = "mainline llama.cpp")]
    pub runtime: Option<RawRuntime>,
    /// Path to the GGUF model file.
    #[config_schema(doc_default = "*required*")]
    pub model: Option<PathBuf>,
    /// Path to an optional vision projector GGUF. Services with an `mmproj` render
    /// a purple `vision` badge.
    pub mmproj: Option<PathBuf>,
    /// Context window size. If unset, a warning is logged and the estimator
    /// defaults to 4096 tokens.
    #[config_schema(default = 4096, doc_default = "`4096` (estimator default)")]
    pub context: Option<u32>,
    /// Number of layers to offload to GPU. Negative or unset offloads all layers.
    /// Must be `0` under `placement = "cpu-only"`.
    #[config_schema(doc_default = "all layers")]
    pub n_gpu_layers: Option<i32>,
    /// MoE expert-offload policy (see [MoE Expert Offload](#moe-expert-offload)).
    #[config_schema(default = crate::flags::expert_offload::OFF)]
    pub expert_offload: Option<RawExpertOffload>,
    /// Enable flash attention. Required for quantised KV cache types
    /// (`cache_type_k`/`cache_type_v` other than `f16`) on mainline llama.cpp;
    /// ik_llama handles quantised caches without this flag.
    #[config_schema(default = false)]
    pub flash_attn: Option<bool>,
    /// KV cache type for keys. Non-`f16` values require `flash_attn = true`
    /// (mainline only; ik_llama is exempt).
    #[config_schema(default = "f16")]
    pub cache_type_k: Option<SmolStr>,
    /// KV cache type for values. Non-`f16` values require `flash_attn = true`
    /// (mainline only; ik_llama is exempt).
    #[config_schema(default = "f16")]
    pub cache_type_v: Option<SmolStr>,
    /// Memory-map the model file.
    #[config_schema(default = true)]
    pub mmap: Option<bool>,
    /// Lock the model in RAM (prevents swapping).
    #[config_schema(default = false)]
    pub mlock: Option<bool>,
    /// Request parallelism (`-np`). With a non-unified KV this splits the context
    /// budget across slots, so each request caps at `context / parallel`.
    #[config_schema(default = 1)]
    pub parallel: Option<u32>,
    /// Speculative-decoding type passed to `--spec-type` (e.g. `"draft-mtp"` for
    /// multi-token prediction).
    pub spec_type: Option<SmolStr>,
    /// Max draft tokens per step (`--spec-draft-n-max`). Only meaningful when
    /// `spec_type` is set.
    pub spec_draft_n_max: Option<u32>,
    /// Separate draft-model GGUF for speculative decoding (`-md` /
    /// `--model-draft`). Requires `spec_type` to be set.
    pub draft_model: Option<PathBuf>,
    /// Use a single unified KV cache pool shared across all parallel slots (`-kvu`
    /// / `--kv-unified`). With `parallel > 1`, idle slots lend their share to
    /// active ones; total KV footprint is unchanged.
    #[config_schema(default = false)]
    pub kv_unified: Option<bool>,
    /// When `false`, pass `--no-cache-idle-slots` so idle slots' prompt-cache state
    /// is dropped (a stability mitigation).
    #[config_schema(default = true)]
    pub cache_idle_slots: Option<bool>,
    /// Host RAM cap for llama-server's prompt cache (`-cram`), which holds
    /// serialized evicted prompts so a returning conversation skips reprocessing.
    /// Always passed through explicitly, so the packer's host reservation and the
    /// runtime's cap are the same number; `0` disables the cache and frees the
    /// reservation with it.
    #[config_schema(default = ananke_tuning::DEFAULT_CACHE_RAM_MB)]
    pub cache_ram_mb: Option<u32>,
    /// Maximum number of context checkpoints llama-server keeps per slot
    /// (`--ctx-checkpoints`). A checkpoint lets a prompt be rewound rather than
    /// reprocessed and costs host RAM, most of all on sliding-window models; `0`
    /// disables them. Passed through explicitly, so a llama.cpp build with another
    /// default does not change the cap. The default is not passed to a service that
    /// sets `LLAMA_ARG_CTX_CHECKPOINTS` in `env`, `container.env`, or
    /// `container.env_passthrough`, or that sets either in its `launcher`. It does
    /// override that variable in the daemon's own environment, which a native
    /// service inherits; set this key instead. The `ik-llama` runtime is only
    /// passed a value that is set here, because its builds from before March 2026
    /// reject the flag.
    #[config_schema(default = 32, doc_default = "`32`; none on `ik-llama`")]
    pub ctx_checkpoints: Option<u32>,
    /// Expose llama-server's Prometheus `/metrics` endpoint. The generation-stall
    /// watchdog needs it and passes `--metrics` automatically while active; an
    /// explicit `metrics = false` suppresses the flag and disables that watchdog.
    #[config_schema(
        doc_default = "`false`, but auto-enabled while the `generation_stall` watchdog is on"
    )]
    pub metrics: Option<bool>,
    /// Expose the `/slots` introspection endpoint. Note: reveals prompt contents -
    /// avoid on network-reachable ports.
    #[config_schema(default = false)]
    pub slots: Option<bool>,
    /// Context batch size (`-b`).
    pub batch_size: Option<u32>,
    /// Physical batch size (`-ub`).
    pub ubatch_size: Option<u32>,
    /// Number of CPU threads (`-t`).
    pub threads: Option<u32>,
    /// Number of CPU threads for batch processing (`-tb`).
    pub threads_batch: Option<u32>,
    /// NUMA thread-and-memory placement strategy (`--numa`): `"distribute"`,
    /// `"isolate"`, `"numactl"`. Unset leaves llama.cpp's default.
    pub numa: Option<SmolStr>,
    /// Use Jinja chat templates.
    #[config_schema(default = false)]
    pub jinja: Option<bool>,
    /// Path to a custom chat template file.
    pub chat_template_file: Option<PathBuf>,
    /// Manual tensor placement rules (e.g. `[ ".ffn_(up|down)_exps.=CPU" ]`).
    /// Incompatible with sharded split modes (`row`/`tensor`).
    pub override_tensor: Option<Vec<String>>,
    /// Sampling parameters (see [Sampling](#sampling)).
    pub sampling: Option<SamplingConfig>,
    /// Estimator overrides (see [Estimation Overrides](#estimation-overrides)).
    pub estimation: Option<EstimationConfig>,
    /// Per-service override of the llama-server executable. Has no effect when
    /// `launcher` is set.
    #[config_schema(doc_default = "daemon's `llama_server` or `$PATH`")]
    pub llama_server: Option<PathBuf>,
    /// Full argv template that replaces the default `llama-server -m <model> ...`
    /// invocation (see [Custom llama-server Binary or
    /// Wrapper](#custom-llama-server-binary-or-wrapper)). Rejected alongside
    /// `[service.container]`.
    pub launcher: Option<Vec<String>>,
    /// Run the service in a container (see [Container
    /// Workloads](#container-workloads)).
    pub container: Option<RawContainerConfig>,
}

/// The `runtime` table of a llama-cpp-template service, tagged by
/// `kind`. Each variant carries only the options that runtime actually
/// has; see [`RawLlamaCppService::runtime`].
#[derive(Debug, Deserialize, Clone, ConfigSchema)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum RawRuntime {
    /// Mainline llama.cpp — the implicit default; carries no options
    /// beyond what the service struct already exposes.
    LlamaCpp,
    /// ikawrakow's ik_llama.cpp fork.
    IkLlama(RawIkSettings),
}

/// ik_llama.cpp-specific knobs (the `runtime` table's fields when
/// `kind = "ik-llama"`).
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawIkSettings {
    /// MLA kernel mode (`-mla`, 0-3). Mode 1 is recommended alongside `dsa = true`:
    /// mode 3 gains about 8% shallow prefill but collapses DSA's deep-prefill
    /// advantage.
    pub mla: Option<u32>,
    /// Enable DSA sparse attention (`-dsa -fidx`). Requires f16 KV.
    pub dsa: Option<bool>,
    /// Attention scratch cap in MiB (`-amb`).
    pub attn_max_batch: Option<u32>,
    /// Repack quants for CPU at load (`-rtr`). Adds load time, and is unnecessary
    /// for the already-CPU-fast KS quants.
    pub runtime_repack: Option<bool>,
}

/// Raw `expert_offload` value before validation: a mode string (`"off"` /
/// `"auto"`) or an integer layer count. Validated into
/// [`crate::OffloadMode`].
#[derive(Debug, Clone, Deserialize, ConfigSchema)]
#[serde(untagged)]
pub enum RawExpertOffload {
    /// `expert_offload = N` — offload exactly N tail-most expert layers.
    Layers(u32),
    /// `expert_offload = "off" | "auto"`.
    Mode(SmolStr),
}

/// Estimator overrides. No transformation between parse and validate layers —
/// this type serves both.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct EstimationConfig {
    /// Override the estimated compute buffer size (MiB).
    pub compute_buffer_mb: Option<u32>,
    /// Multiplier applied to the estimated VRAM footprint.
    pub safety_factor: Option<f32>,
}

/// Sampling parameters that map to `llama-server` CLI flags. Only the knobs
/// we actually forward are accepted; unknown keys surface as parse errors
/// rather than silently being dropped. Shared between parse and validate
/// layers — validation is a no-op for this type.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct SamplingConfig {
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold.
    pub top_p: Option<f32>,
    /// Top-k sampling limit.
    pub top_k: Option<u32>,
    /// Minimum-p sampling threshold.
    pub min_p: Option<f32>,
    /// Repeat penalty applied to generated tokens.
    pub repeat_penalty: Option<f32>,
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::parse::{RawService, parse_toml};

    #[test]
    fn parses_mtp_spec_keys() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
parallel = 4
spec_type = "draft-mtp"
spec_draft_n_max = 2
draft_model = "/m/mtp-draft.gguf"
kv_unified = true
cache_idle_slots = false
metrics = true
slots = true
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let RawService::LlamaCpp(lc) = &cfg.services[0] else {
            panic!("expected LlamaCpp variant");
        };
        assert_eq!(lc.parallel, Some(4));
        assert_eq!(lc.spec_type.as_deref(), Some("draft-mtp"));
        assert_eq!(lc.spec_draft_n_max, Some(2));
        assert_eq!(
            lc.draft_model.as_deref(),
            Some(std::path::Path::new("/m/mtp-draft.gguf"))
        );
        assert_eq!(lc.kv_unified, Some(true));
        assert_eq!(lc.cache_idle_slots, Some(false));
        assert_eq!(lc.metrics, Some(true));
        assert_eq!(lc.slots, Some(true));
    }
}
