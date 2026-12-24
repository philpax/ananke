//! Validate the `llama-cpp`-template body of a service: model paths, runtime
//! flavour, KV cache settings, split mode, and the launcher template.

use std::{collections::BTreeMap, path::PathBuf};

use ananke_errors::ExpectedError;
use smol_str::SmolStr;

use crate::{
    flags,
    parse::{RawExpertOffload, RawLlamaCppService, RawRuntime},
    validate::{
        IkSettings, LlamaCppConfig, NumaStrategy, OffloadMode, PlaceholderChecker, Runtime,
        RuntimeConfig, fail,
    },
};

pub(crate) fn validate_llama_cpp(
    name: &SmolStr,
    lc: &RawLlamaCppService,
    daemon_llama_server: Option<&std::path::Path>,
    checker: &dyn PlaceholderChecker,
) -> Result<LlamaCppConfig, ExpectedError> {
    let model = lc.model.clone().ok_or_else(|| {
        fail(format!(
            "service {name}: template llama-cpp requires `model`"
        ))
    })?;
    let runtime = match &lc.runtime {
        None | Some(RawRuntime::LlamaCpp) => {
            // ik's --spec-type takes "mtp:..." specs; mainline's takes
            // "draft-mtp". Catch the cross-runtime mixup at parse time.
            if let Some(st) = lc.spec_type.as_deref()
                && st.starts_with("mtp:")
            {
                return Err(fail(format!(
                    "service {name}: spec_type `{st}` is ik_llama syntax; \
                     mainline llama.cpp expects e.g. \"draft-mtp\" (or set \
                     runtime = {{ kind = \"ik-llama\" }})"
                )));
            }
            RuntimeConfig::Mainline
        }
        Some(RawRuntime::IkLlama(ik)) => {
            if let Some(m) = ik.mla
                && m > 3
            {
                return Err(fail(format!(
                    "service {name}: runtime.mla={m} is invalid \
                     (ik_llama accepts 0-3)"
                )));
            }
            if let Some(st) = lc.spec_type.as_deref()
                && st.starts_with("draft-")
            {
                return Err(fail(format!(
                    "service {name}: spec_type `{st}` is mainline syntax; \
                     ik_llama expects e.g. \"mtp:n_max=4,p_min=0.5\""
                )));
            }
            if ik.dsa == Some(true) {
                for (key, val) in [
                    ("cache_type_k", lc.cache_type_k.as_deref()),
                    ("cache_type_v", lc.cache_type_v.as_deref()),
                ] {
                    if let Some(v) = val
                        && v != "f16"
                    {
                        return Err(fail(format!(
                            "service {name}: runtime.dsa=true requires f16 \
                             KV, but {key}={v} (ik_llama's -dsa -fidx \
                             rejects quantised cache types)"
                        )));
                    }
                }
            }
            RuntimeConfig::Ik(IkSettings {
                mla: ik.mla,
                dsa: ik.dsa.unwrap_or(false),
                attn_max_batch: ik.attn_max_batch,
                runtime_repack: ik.runtime_repack.unwrap_or(false),
            })
        }
    };

    if let RuntimeConfig::Ik(ik) = &runtime
        && ik.attn_max_batch == Some(0)
    {
        return Err(fail(format!(
            "service {name}: runtime.attn_max_batch must be > 0"
        )));
    }

    let flash = lc
        .flash_attn
        .unwrap_or(RawLlamaCppService::DEFAULT_FLASH_ATTN);
    // ik_llama predates mainline's FA-required-for-quantised-KV rule and
    // handles quantised caches without the flag, so the check is
    // mainline-only.
    if runtime.fork() == Runtime::Mainline {
        for (key, val) in [
            ("cache_type_k", lc.cache_type_k.as_deref()),
            ("cache_type_v", lc.cache_type_v.as_deref()),
        ] {
            if let Some(v) = val
                && v != "f16"
                && !flash
            {
                return Err(fail(format!(
                    "service {name}: {key}={v} requires flash_attn=true \
                     (llama.cpp requires FA for quantised KV)"
                )));
            }
        }
    }

    if lc.draft_model.is_some() && lc.spec_type.is_none() {
        return Err(fail(format!(
            "service {name}: draft_model requires spec_type to be set \
             (e.g. spec_type = \"draft-mtp\")"
        )));
    }

    let launcher = match &lc.launcher {
        None => None,
        Some(argv) => {
            if argv.is_empty() {
                return Err(fail(format!(
                    "service {name}: launcher is present but empty"
                )));
            }
            checker.check(name, "launcher", argv)?;
            Some(argv.clone())
        }
    };
    let binary = lc
        .llama_server
        .clone()
        .or_else(|| daemon_llama_server.map(std::path::Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("llama-server"));

    let expert_offload = match &lc.expert_offload {
        None => OffloadMode::Off,
        Some(RawExpertOffload::Layers(n)) => OffloadMode::Layers(*n),
        Some(RawExpertOffload::Mode(s)) => match s.as_str() {
            flags::expert_offload::OFF => OffloadMode::Off,
            flags::expert_offload::AUTO => OffloadMode::Auto,
            other => {
                return Err(fail(format!(
                    "service {name}: expert_offload `{other}` is invalid \
                     (expected {}, or an integer layer count)",
                    flags::quoted_list(flags::expert_offload::ALL)
                )));
            }
        },
    };

    let numa = match lc.numa.as_deref() {
        None => None,
        Some(s) => Some(NumaStrategy::from_flag(s).ok_or_else(|| {
            fail(format!(
                "service {name}: numa `{s}` is invalid (expected {})",
                NumaStrategy::valid_values()
            ))
        })?),
    };

    if let Some(cap) = lc.ctx_checkpoints
        && i32::try_from(cap).is_err()
    {
        return Err(fail(format!(
            "service {name}: ctx_checkpoints={cap} is too large \
             (llama.cpp reads it as a signed 32-bit integer, at most {})",
            i32::MAX
        )));
    }
    let ctx_checkpoints = lc.ctx_checkpoints.or_else(|| {
        let default_applies =
            runtime.fork() == Runtime::Mainline && !sets_ctx_checkpoints_elsewhere(lc);
        default_applies.then_some(RawLlamaCppService::DEFAULT_CTX_CHECKPOINTS)
    });

    Ok(LlamaCppConfig {
        runtime,
        model,
        mmproj: lc.mmproj.clone(),
        context: lc.context,
        n_gpu_layers: lc.n_gpu_layers,
        expert_offload,
        flash_attn: lc.flash_attn,
        cache_type_k: lc.cache_type_k.clone(),
        cache_type_v: lc.cache_type_v.clone(),
        mmap: lc.mmap,
        mlock: lc.mlock,
        parallel: lc.parallel,
        spec_type: lc.spec_type.clone(),
        spec_draft_n_max: lc.spec_draft_n_max,
        draft_model: lc.draft_model.clone(),
        kv_unified: lc.kv_unified,
        cache_idle_slots: lc.cache_idle_slots,
        cache_ram_mb: lc.cache_ram_mb,
        ctx_checkpoints,
        metrics: lc.metrics,
        slots: lc.slots,
        batch_size: lc.batch_size,
        ubatch_size: lc.ubatch_size,
        threads: lc.threads,
        threads_batch: lc.threads_batch,
        numa,
        jinja: lc.jinja,
        chat_template_file: lc.chat_template_file.clone(),
        override_tensor: lc.override_tensor.clone().unwrap_or_default(),
        sampling: lc.sampling.clone().unwrap_or_default(),
        estimation: lc.estimation.clone().unwrap_or_default(),
        binary,
        launcher,
    })
}

/// Whether the operator already sets the checkpoint cap where a flag from ananke
/// would override it: in the environment, or in the launcher's own argv. A
/// launcher entry may hold a whole shell command, so it is searched rather than
/// compared.
fn sets_ctx_checkpoints_elsewhere(lc: &RawLlamaCppService) -> bool {
    let variable = flags::ctx_checkpoints::ENV;
    let in_env = |env: &Option<BTreeMap<String, String>>| {
        env.as_ref().is_some_and(|env| env.contains_key(variable))
    };
    let in_container = lc.container.as_ref().is_some_and(|container| {
        let mut passed = container.env_passthrough.iter().flatten();
        in_env(&container.env) || passed.any(|name| name == variable)
    });
    let in_launcher = lc.launcher.iter().flatten().any(|entry| {
        let mut names = flags::ctx_checkpoints::FLAGS.iter().chain([&variable]);
        names.any(|name| entry.contains(name))
    });
    in_env(&lc.common.env) || in_container || in_launcher
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::{
        parse::parse_toml,
        validate::{test_fixtures::parse_and_merge, validate},
    };

    const GOOD: &str = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
context = 8192
flash_attn = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"
devices.placement = "gpu-only"
devices.placement_override = { "gpu:0" = 18944 }
lifecycle = "persistent"
"#;

    #[test]
    fn draft_model_requires_spec_type() {
        let cfg = parse_and_merge(
            r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
context = 4096
draft_model = "/m/mtp-draft.gguf"
lifecycle = "persistent"
"#,
        );
        let err = validate(&cfg).unwrap_err();
        assert!(
            format!("{err}").contains("draft_model requires spec_type"),
            "got: {err}"
        );
    }

    #[test]
    fn draft_model_with_spec_type_validates() {
        let cfg = parse_and_merge(
            r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
context = 4096
flash_attn = true
spec_type = "draft-mtp"
draft_model = "/m/mtp-draft.gguf"
kv_unified = true
cache_idle_slots = false
metrics = true
slots = true
lifecycle = "persistent"
"#,
        );
        let ec = validate(&cfg).unwrap();
        let lc = ec.services[0].llama_cpp().unwrap();
        assert_eq!(
            lc.draft_model.as_deref(),
            Some(std::path::Path::new("/m/mtp-draft.gguf"))
        );
        assert_eq!(lc.kv_unified, Some(true));
        assert_eq!(lc.cache_idle_slots, Some(false));
        assert_eq!(lc.metrics, Some(true));
        assert_eq!(lc.slots, Some(true));
    }

    #[test]
    fn ctx_checkpoints_default_applies_to_mainline_only() {
        let resolved = |lines: &str| {
            let cfg = parse_and_merge(&format!(
                r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
{lines}
"#
            ));
            let ec = validate(&cfg).unwrap();
            ec.services[0].llama_cpp().unwrap().ctx_checkpoints
        };
        let ik = r#"runtime = { kind = "ik-llama" }"#;
        assert_eq!(resolved(""), Some(32));
        assert_eq!(resolved("ctx_checkpoints = 0"), Some(0));
        assert_eq!(resolved(ik), None);
        assert_eq!(resolved(&format!("{ik}\nctx_checkpoints = 4")), Some(4));

        // A flag would override each of these, so only an explicit key adds one.
        for elsewhere in [
            r#"env = { LLAMA_ARG_CTX_CHECKPOINTS = "8" }"#,
            r#"container = { image = "x", container_port = 8080, env = { LLAMA_ARG_CTX_CHECKPOINTS = "8" } }"#,
            r#"container = { image = "x", container_port = 8080, env_passthrough = ["LLAMA_ARG_CTX_CHECKPOINTS"] }"#,
            r#"launcher = ["llama-server", "-m", "${model}", "--ctx-checkpoints", "8", "${args}"]"#,
            r#"launcher = ["llama-server", "-m", "${model}", "-ctxcp", "8", "${args}"]"#,
            r#"launcher = ["env", "LLAMA_ARG_CTX_CHECKPOINTS=8", "llama-server", "-m", "${model}", "${args}"]"#,
            r#"launcher = ["sh", "-c", "exec llama-server --swa-checkpoints 8 \"$@\"", "sh", "-m", "${model}", "${args}"]"#,
        ] {
            assert_eq!(resolved(elsewhere), None, "{elsewhere}");
            let explicit = format!("ctx_checkpoints = 4\n{elsewhere}");
            assert_eq!(resolved(&explicit), Some(4), "{elsewhere}");
        }
        for unrelated in [
            r#"env = { LLAMA_ARG_CACHE_RAM = "0" }"#,
            r#"container = { image = "x", container_port = 8080, env_passthrough = ["HF_TOKEN"] }"#,
            r#"launcher = ["wrapper", "-m", "${model}", "${args}"]"#,
        ] {
            assert_eq!(resolved(unrelated), Some(32), "{unrelated}");
        }
    }

    #[test]
    fn ctx_checkpoints_must_fit_the_runtimes_integer() {
        let validated = |cap: u32| {
            validate(&parse_and_merge(&format!(
                r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
ctx_checkpoints = {cap}
"#
            )))
        };
        assert!(validated(i32::MAX as u32).is_ok());
        let error = validated(i32::MAX as u32 + 1).unwrap_err().to_string();
        assert!(
            error.contains("ctx_checkpoints=2147483648 is too large"),
            "{error}"
        );
    }

    #[test]
    fn n_cpu_moe_is_rejected_as_unknown_field() {
        // `n_cpu_moe` is not a config key; deny_unknown_fields surfaces it
        // as an error rather than dropping it in silence.
        let err = parse_toml(
            r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
n_cpu_moe = 8
"#,
            Path::new("/t"),
        )
        .unwrap_err();
        assert!(
            format!("{err}").contains("n_cpu_moe"),
            "unknown-field error should name n_cpu_moe, got: {err}"
        );
    }
    #[test]
    fn phase3_accepts_missing_placement_override() {
        let cfg = parse_and_merge(
            r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
context = 4096
devices.placement = "gpu-only"
lifecycle = "persistent"
"#,
        );
        let ec = validate(&cfg).unwrap();
        assert!(ec.services[0].placement_override.is_empty());
    }
    #[test]
    fn rejects_quantised_kv_without_flash_attn() {
        let cfg = parse_and_merge(
            r#"
[[service]]
name = "a"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
flash_attn = false
cache_type_k = "q8_0"
lifecycle = "persistent"
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let err = validate(&cfg).unwrap_err();
        assert!(format!("{err}").contains("flash_attn"));
    }

    #[test]
    fn rejects_cpu_only_with_ngl_nonzero() {
        let cfg = parse_and_merge(
            r#"
[[service]]
name = "a"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
n_gpu_layers = 10
devices.placement = "cpu-only"
devices.placement_override = { "cpu" = 1000 }
lifecycle = "persistent"
"#,
        );
        let err = validate(&cfg).unwrap_err();
        assert!(format!("{err}").contains("cpu-only"));
    }
    #[test]
    fn llama_server_defaults_to_path_lookup() {
        let cfg = parse_and_merge(GOOD);
        let ec = validate(&cfg).unwrap();
        let lc = ec.services[0].llama_cpp().unwrap();
        assert_eq!(lc.binary, PathBuf::from("llama-server"));
        assert!(lc.launcher.is_none());
    }

    #[test]
    fn daemon_llama_server_default_applies_when_service_unset() {
        let cfg = parse_and_merge(
            r#"
[daemon]
llama_server = "/opt/llama-build/llama-server"

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let ec = validate(&cfg).unwrap();
        let lc = ec.services[0].llama_cpp().unwrap();
        assert_eq!(lc.binary, PathBuf::from("/opt/llama-build/llama-server"));
    }

    #[test]
    fn service_llama_server_overrides_daemon_default() {
        let cfg = parse_and_merge(
            r#"
[daemon]
llama_server = "/opt/global"

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11000
llama_server = "/opt/per-service"
devices.placement_override = { "gpu:0" = 1000 }
"#,
        );
        let ec = validate(&cfg).unwrap();
        let lc = ec.services[0].llama_cpp().unwrap();
        assert_eq!(lc.binary, PathBuf::from("/opt/per-service"));
    }
}
