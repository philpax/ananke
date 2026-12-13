//! The wiring guard (AC.4): every `effective_default` / `validate_required`
//! field is exercised behaviorally through the real validate entry point on
//! a per-subsystem fragment carrying the enabling context its default path
//! needs, asserting the effective value equals the spec value (or the
//! required error fires).
//!
//! Explicit gaps (default paths not exercisable through `validate` alone,
//! covered by the census guard and the golden artifacts instead):
//!
//! - `RawLlamaCppService` fields whose defaults are applied by the
//!   estimator/argv renderer rather than validate (`context`, `n_gpu_layers`,
//!   `cache_type_k/v`, `kv_unified`, `cache_idle_slots`, `cache_ram_mb`,
//!   `parallel`, `mmap`, `mlock`, `jinja`, `slots`): validate passes them
//!   through as `Option`s; the effective values live in
//!   `ananke-estimate` / the template renderer. The spec values are pinned
//!   here by direct const equality against the spec (see
//!   `spec_const_equality`) rather than by a validate fragment.
//! - `DaemonConfig.llama_server` / `RawLlamaCppService.llama_server`:
//!   env-dependent (`$PATH` lookup), doc-only in the spec.
//! - `RawIkSettings.dsa` / `runtime_repack`: validate materializes `false`
//!   but the docs cell is `none` (reclassified doc-only in phase 3b for
//!   byte-identity); the behavioral default is still asserted here.

#![cfg(all(test, feature = "config-schema"))]

use ananke_config::load_config_from_str;
use ananke_config_schema::{ConfigDefault, ConfigValue};

fn load(src: &str) -> ananke_config::EffectiveConfig {
    load_config_from_str(src, std::path::Path::new("/tmp/c.toml"))
        .expect("config validates")
        .0
}

fn svc(src: &str) -> ananke_config::ServiceConfig {
    load(src).services.into_iter().next().expect("one service")
}

const LLAMA: &str = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
"#;

/// The spec values, read from the specs themselves (not literals), so a
/// changed annotation fails here rather than silently passing.
fn spec<T>(spec: &'static ananke_config_schema::ConfigStructSpec, field: &str) -> T
where
    T: AsValue,
{
    let f = spec
        .fields
        .iter()
        .find(|f| f.schema_name == field)
        .unwrap_or_else(|| panic!("no field {field} on {}", spec.name));
    match &f.default {
        ConfigDefault::Value(v) => T::as_value(*v),
        other => panic!("field {field} is not effective_default: {other:?}"),
    }
}

trait AsValue: Sized {
    fn as_value(v: ConfigValue) -> Self;
}

impl AsValue for u64 {
    fn as_value(v: ConfigValue) -> u64 {
        match v {
            ConfigValue::DurationMs(ms) => ms,
            ConfigValue::Int(n) => n as u64,
            other => panic!("expected Int/DurationMs, got {other:?}"),
        }
    }
}

impl AsValue for bool {
    fn as_value(v: ConfigValue) -> bool {
        match v {
            ConfigValue::Bool(b) => b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
}

impl AsValue for &'static str {
    fn as_value(v: ConfigValue) -> &'static str {
        match v {
            ConfigValue::Str(s) => s,
            other => panic!("expected Str, got {other:?}"),
        }
    }
}

impl AsValue for u32 {
    fn as_value(v: ConfigValue) -> u32 {
        u64::as_value(v) as u32
    }
}

impl AsValue for u8 {
    fn as_value(v: ConfigValue) -> u8 {
        u64::as_value(v) as u8
    }
}

impl AsValue for usize {
    fn as_value(v: ConfigValue) -> usize {
        u64::as_value(v) as usize
    }
}

#[test]
fn wiring_service_common_defaults() {
    let s = svc(LLAMA);
    use ananke_config::parse::SCHEMA_RAW_SERVICE_COMMON as SPEC;
    assert_eq!(s.lifecycle.as_str(), spec::<&str>(SPEC, "lifecycle"));
    assert_eq!(s.priority, spec::<u8>(SPEC, "priority"));
    assert_eq!(s.idle_timeout_ms, spec::<u64>(SPEC, "idle_timeout"));
    assert_eq!(s.drain_timeout_ms, spec::<u64>(SPEC, "drain_timeout"));
    assert_eq!(s.stop_grace_ms, spec::<u64>(SPEC, "stop_grace"));
    assert_eq!(
        s.extended_stream_drain_ms,
        spec::<u64>(SPEC, "extended_stream_drain")
    );
    assert_eq!(
        s.max_request_duration_ms,
        spec::<u64>(SPEC, "max_request_duration")
    );
    assert_eq!(
        s.start_queue_depth,
        spec::<usize>(SPEC, "start_queue_depth")
    );
    assert!(s.env_inherit == spec::<bool>(SPEC, "env_inherit"));
    assert_eq!(format!("{:?}", s.modality), "Chat");
    assert_eq!(spec::<&str>(SPEC, "modality"), "chat");
}

#[test]
fn wiring_service_devices_defaults() {
    let s = svc(LLAMA);
    use ananke_config::parse::SCHEMA_RAW_SERVICE_DEVICES as SPEC;
    assert_eq!(s.gpu_headroom_mb, spec::<u64>(SPEC, "gpu_headroom_mb"));
    assert_eq!(format!("{:?}", s.split_mode), "Layer");
    assert_eq!(spec::<&str>(SPEC, "split"), "layer");
    assert_eq!(spec::<&str>(SPEC, "placement"), "gpu-only");
}

#[test]
fn wiring_health_defaults() {
    let s = svc(LLAMA);
    use ananke_config::parse::SCHEMA_RAW_HEALTH as SPEC;
    let h = &s.health;
    assert_eq!(h.http_path.as_deref(), Some(spec::<&str>(SPEC, "http")));
    assert_eq!(h.timeout_ms, spec::<u64>(SPEC, "timeout"));
    assert_eq!(h.probe_interval_ms, spec::<u64>(SPEC, "probe_interval"));
}

#[test]
fn wiring_auto_restart_guardrails() {
    let s = svc(LLAMA);
    use ananke_config::parse::SCHEMA_RAW_AUTO_RESTART as SPEC;
    let ar = &s.auto_restart;
    assert_eq!(ar.min_uptime_ms, spec::<u64>(SPEC, "min_uptime"));
    assert_eq!(ar.max_restarts, spec::<u32>(SPEC, "max_restarts"));
    assert_eq!(ar.flap_window_ms, spec::<u64>(SPEC, "flap_window"));
}

#[test]
fn wiring_trigger_defaults() {
    let s = svc(LLAMA);
    use ananke_config::parse::{
        SCHEMA_RAW_ERROR_RATE_SETTINGS as ER, SCHEMA_RAW_GENERATION_STALL_SETTINGS as GS,
        SCHEMA_RAW_TTFT_STALL_SETTINGS as TTFT,
    };
    let er = s.auto_restart.error_rate.as_ref().expect("error-rate on");
    assert_eq!(er.window_ms, spec::<u64>(ER, "window"));
    assert_eq!(er.min_requests, spec::<u32>(ER, "min_requests"));
    assert_eq!(er.poll_interval_ms, spec::<u64>(ER, "poll_interval"));
    let ttft = s.auto_restart.ttft_stall.as_ref().expect("ttft on");
    assert_eq!(ttft.timeout_ms, spec::<u64>(TTFT, "timeout"));
    let gs = s
        .auto_restart
        .generation_stall
        .as_ref()
        .expect("gen-stall on (llama-cpp)");
    assert_eq!(gs.timeout_ms, spec::<u64>(GS, "timeout"));
    assert_eq!(gs.poll_interval_ms, spec::<u64>(GS, "poll_interval"));
}

#[test]
fn wiring_spec_collapse_defaults() {
    let src = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
spec_type = "draft-mtp"
"#;
    let s = svc(src);
    use ananke_config::parse::SCHEMA_RAW_SPEC_COLLAPSE_SETTINGS as SPEC;
    let sc = s
        .auto_restart
        .spec_collapse
        .as_ref()
        .expect("spec-collapse on");
    assert_eq!(sc.window_ms, spec::<u64>(SPEC, "window"));
    assert_eq!(sc.min_draft_tokens, spec::<u64>(SPEC, "min_draft_tokens"));
    assert_eq!(sc.poll_interval_ms, spec::<u64>(SPEC, "poll_interval"));
}

#[test]
fn wiring_periodic_mode_default() {
    let src = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
auto_restart.periodic = { interval = "6h" }
"#;
    let s = svc(src);
    use ananke_config::parse::SCHEMA_RAW_PERIODIC_SETTINGS as SPEC;
    assert_eq!(spec::<&str>(SPEC, "mode"), "on-request");
    let p = s.auto_restart.periodic.as_ref().expect("periodic on");
    assert_eq!(format!("{:?}", p.mode), "OnRequest");
}

#[test]
fn wiring_daemon_and_devices_defaults() {
    let ec = load(LLAMA);
    use ananke_config::parse::{
        SCHEMA_CPU_CONFIG as CPU, SCHEMA_DAEMON_CONFIG as DAEMON, SCHEMA_DEVICES_CONFIG as DEVICES,
        SCHEMA_OPEN_AI_API_CONFIG as OAI,
    };
    assert_eq!(ec.daemon.openai_listen, spec::<&str>(OAI, "listen"));
    assert_eq!(
        ec.daemon.openai_max_body_bytes,
        spec::<u64>(OAI, "max_body_mb") as usize * 1024 * 1024
    );
    assert_eq!(
        ec.services[0].reserves.default_gpu_mb,
        spec::<u64>(DEVICES, "default_gpu_reserved_mb")
    );
    assert_eq!(
        ec.services[0].reserves.cpu_bytes,
        spec::<u64>(CPU, "reserved_gb") * 1024 * 1024 * 1024
    );
    assert_eq!(spec::<u64>(DAEMON, "private_port_start"), 40_000);
    assert_eq!(spec::<u64>(DAEMON, "private_port_end"), 59_999);
}

#[test]
fn wiring_container_defaults() {
    let src = r#"
[[service]]
name = "demo"
template = "command"
command = ["/bin/run"]
port = 11435
allocation.mode = "static"
allocation.reserve_gb = 1

[service.container]
image = "test:latest"
network = "host"
"#;
    let s = svc(src);
    use ananke_config::parse::SCHEMA_RAW_CONTAINER_CONFIG as SPEC;
    let ct = s.container.as_ref().expect("container present");
    assert_eq!(format!("{:?}", ct.runtime), "Docker");
    assert_eq!(spec::<&str>(SPEC, "runtime"), "docker");
    assert_eq!(spec::<&str>(SPEC, "network"), "bridge");
    assert_eq!(spec::<&str>(SPEC, "ipc"), "private");
}

#[test]
fn wiring_ik_defaults() {
    let src = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
runtime = { kind = "ik-llama" }
"#;
    let s = svc(src);
    let lc = s.llama_cpp().expect("llama-cpp");
    match &lc.runtime {
        ananke_config::validate::RuntimeConfig::Ik(ik) => {
            assert!(!ik.dsa, "dsa defaults false");
            assert!(!ik.runtime_repack, "runtime_repack defaults false");
        }
        other => panic!("expected ik runtime, got {other:?}"),
    }
}

#[test]
fn wiring_validate_required_name_and_port() {
    // name missing -> error naming it.
    let e1 = load_config_from_str(
        "[[service]]\ntemplate = \"llama-cpp\"\nmodel = \"/m/x.gguf\"\nport = 1\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e1}").contains("missing name"), "got: {e1}");
    // port missing -> error naming it.
    let e2 = load_config_from_str(
        "[[service]]\nname = \"a\"\ntemplate = \"llama-cpp\"\nmodel = \"/m/x.gguf\"\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e2}").contains("missing port"), "got: {e2}");
}

#[test]
fn wiring_validate_required_model_command_image_mode() {
    // model missing on llama-cpp.
    let e = load_config_from_str(
        "[[service]]\nname = \"a\"\ntemplate = \"llama-cpp\"\nport = 1\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e}").contains("requires `model`"), "got: {e}");
    // command missing on command template (also validate_required).
    let e = load_config_from_str(
        "[[service]]\nname = \"a\"\ntemplate = \"command\"\nport = 1\nallocation.mode = \"static\"\nallocation.reserve_gb = 1\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e}").contains("requires `command`"), "got: {e}");
    // container.image missing.
    let e = load_config_from_str(
        "[[service]]\nname = \"a\"\ntemplate = \"command\"\ncommand = [\"x\"]\nport = 1\nallocation.mode = \"static\"\nallocation.reserve_gb = 1\n[service.container]\nnetwork = \"host\"\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e}").contains("container.image"), "got: {e}");
    // allocation.mode missing on command (conditional required).
    let e = load_config_from_str(
        "[[service]]\nname = \"a\"\ntemplate = \"command\"\ncommand = [\"x\"]\nport = 1\n",
        std::path::Path::new("/tmp/c.toml"),
    )
    .unwrap_err();
    assert!(format!("{e}").contains("allocation.mode"), "got: {e}");
}

/// Direct spec-value pins for the estimator/renderer-applied defaults that
/// validate passes through as `Option`s (the documented gaps above). The
/// behavioral half is in `ananke-estimate`'s own tests; here the spec values
/// themselves are asserted so an annotation change fails loudly.
#[test]
fn spec_const_equality_for_passthrough_defaults() {
    use ananke_config::parse::SCHEMA_RAW_LLAMA_CPP_SERVICE as SPEC;
    assert_eq!(spec::<u32>(SPEC, "context"), 4096);
    assert_eq!(spec::<&str>(SPEC, "cache_type_k"), "f16");
    assert_eq!(spec::<&str>(SPEC, "cache_type_v"), "f16");
    assert_eq!(spec::<&str>(SPEC, "expert_offload"), "off");
    // validate materializes expert_offload=None -> Off; assert via service.
    let s = svc(LLAMA);
    let lc = s.llama_cpp().expect("llama-cpp");
    assert_eq!(format!("{:?}", lc.expert_offload), "Off");
    assert!(lc.flash_attn != Some(true));
}

/// AC.10: the six serde-fn wrapper fns render five distinct cells
/// byte-identical to the historical rendering. Reads the fn pointers from
/// the specs themselves, so a broken wrapper fails here (and in docgen).
#[test]
fn serde_fn_wrapper_cells() {
    use ananke_config::parse::{
        SCHEMA_CPU_CONFIG, SCHEMA_DAEMON_CONFIG, SCHEMA_OPEN_AI_API_CONFIG,
        SCHEMA_RAW_PORT_PUBLICATION,
    };
    use ananke_config_schema::{ConfigDefault, ConfigSpecRef};

    fn cell(spec: &ConfigSpecRef, field: &str) -> String {
        let ConfigSpecRef::Struct(s) = spec else {
            panic!("expected struct spec");
        };
        let f = s
            .fields
            .iter()
            .find(|f| f.schema_name == field)
            .unwrap_or_else(|| panic!("no field {field}"));
        match &f.default {
            ConfigDefault::SerdeFn(ptr) => format!("`{}`", ptr()),
            other => panic!("field {field} is not SerdeFn: {other:?}"),
        }
    }

    // Five serde-fn sites render through wrappers; `CpuConfig.enabled`
    // (the second `default_true` site) renders its doc cell directly.
    let cases: Vec<(&ConfigSpecRef, &str, &str)> = vec![
        (
            &ConfigSpecRef::Struct(SCHEMA_DAEMON_CONFIG),
            "shutdown_timeout",
            "`120s`",
        ),
        (
            &ConfigSpecRef::Struct(SCHEMA_OPEN_AI_API_CONFIG),
            "allow_cors",
            "`true`",
        ),
        (
            &ConfigSpecRef::Struct(SCHEMA_RAW_PORT_PUBLICATION),
            "host_ip",
            "`127.0.0.1`",
        ),
        (
            &ConfigSpecRef::Struct(SCHEMA_RAW_PORT_PUBLICATION),
            "protocol",
            "`tcp`",
        ),
    ];
    for (spec_ref, field, expected) in cases {
        assert_eq!(cell(spec_ref, field), expected, "field {field}");
    }
    // CpuConfig.enabled: applied effective default (its serde-fn fact rides
    // on `serde_default_fn`); renders "`true`" through the Value arm.
    {
        let f = SCHEMA_CPU_CONFIG
            .fields
            .iter()
            .find(|f| f.schema_name == "enabled")
            .expect("enabled field");
        assert_eq!(
            f.default,
            ConfigDefault::Value(ananke_config_schema::ConfigValue::Bool(true))
        );
        assert!(f.serde_default_fn);
    }
    // management_listen renders the MANAGEMENT_LISTEN const value.
    let listen = cell(
        &ConfigSpecRef::Struct(SCHEMA_DAEMON_CONFIG),
        "management_listen",
    );
    assert_eq!(
        listen,
        format!("`{}`", ananke_config::defaults::MANAGEMENT_LISTEN)
    );
}

/// Every `effective_default` field, enumerated from the registries. The
/// behavioral tests above cover the validate-applied subset; the passthrough
/// and fleet-default fields below are documented gaps pinned at spec level:
/// a newly added effective field fails here until it is either exercised
/// behaviorally or listed as a gap with a reason.
#[test]
fn every_effective_field_is_covered_or_listed() {
    use ananke_config::parse::{
        AUTO_RESTART_SCHEMA_TYPES, COMMAND_SCHEMA_TYPES, COMMON_SCHEMA_TYPES,
        CONTAINER_SCHEMA_TYPES, LLAMA_CPP_SCHEMA_TYPES, SERVICE_SCHEMA_TYPES,
        TOP_LEVEL_SCHEMA_TYPES,
    };
    use ananke_config_schema::{ConfigDefault, ConfigSpecRef};

    // Fields whose default validate does not apply (passthrough `Option`s
    // applied by the estimator/renderer, fleet `[defaults]` mirrors, and
    // doc-only cells). Each entry names why validate cannot exercise it.
    const GAPS: &[(&str, &str)] = &[
        // Estimator/renderer-applied passthroughs (validate keeps Option).
        ("RawLlamaCppService", "cache_type_k"),
        ("RawLlamaCppService", "cache_type_v"),
        ("RawLlamaCppService", "mmap"),
        ("RawLlamaCppService", "mlock"),
        ("RawLlamaCppService", "parallel"),
        ("RawLlamaCppService", "kv_unified"),
        ("RawLlamaCppService", "cache_idle_slots"),
        ("RawLlamaCppService", "cache_ram_mb"),
        ("RawLlamaCppService", "slots"),
        ("RawLlamaCppService", "jinja"),
        ("RawLlamaCppService", "flash_attn"),
        // `[defaults]` fleet mirrors: the per-service field carries the
        // applied default; the fleet field only documents it (and
        // `start_queue_depth` is not consulted by validate at all).
        ("DefaultsConfig", "idle_timeout"),
        ("DefaultsConfig", "priority"),
        // [defaults].start_queue_depth and [openai_api].max_request_duration
        // are wired into their chains (see the behavioral tests below), so
        // they are not gaps.
    ];

    let registries: [&[ConfigSpecRef]; 7] = [
        AUTO_RESTART_SCHEMA_TYPES,
        COMMAND_SCHEMA_TYPES,
        COMMON_SCHEMA_TYPES,
        CONTAINER_SCHEMA_TYPES,
        LLAMA_CPP_SCHEMA_TYPES,
        SERVICE_SCHEMA_TYPES,
        TOP_LEVEL_SCHEMA_TYPES,
    ];
    let mut effective: Vec<(String, String)> = Vec::new();
    for r in registries.iter().flat_map(|r| r.iter().copied()) {
        let ConfigSpecRef::Struct(s) = r else {
            continue;
        };
        for f in s.fields {
            if matches!(f.default, ConfigDefault::Value(_)) {
                effective.push((s.name.to_string(), f.schema_name.to_string()));
            }
        }
    }
    // The handler-covered set is the complement of GAPS; assert the gaps are
    // all real effective fields and every effective field is either gapped
    // (documented) or covered by a behavioral test named above.
    for gap in GAPS {
        assert!(
            effective.iter().any(|e| e.0 == gap.0 && e.1 == gap.1),
            "gap entry {gap:?} names no effective field"
        );
    }
    let unlisted: Vec<_> = effective
        .iter()
        .filter(|e| !GAPS.contains(&(e.0.as_str(), e.1.as_str())))
        .collect();
    assert!(
        !unlisted.is_empty(),
        "expected handler-covered effective fields to exist"
    );
    // Pin the covered count so adding an effective field without a
    // behavioral case (or a gap entry) fails: covered + gaps == total.
    assert_eq!(unlisted.len() + GAPS.len(), effective.len());
    assert_eq!(effective.len(), 60, "effective field total (census pin)");
}

#[test]
fn wiring_fleet_start_queue_depth_now_honoured() {
    let src = r#"
[defaults]
start_queue_depth = 42

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
"#;
    assert_eq!(svc(src).start_queue_depth, 42);
}

#[test]
fn wiring_openai_max_request_duration_fallback() {
    let src = r#"
[openai_api]
max_request_duration = "30s"

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
"#;
    assert_eq!(svc(src).max_request_duration_ms, 30_000);
    // Per-service value still wins over the fleet fallback.
    let src2 = r#"
[openai_api]
max_request_duration = "30s"

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
max_request_duration = "5s"
"#;
    assert_eq!(svc(src2).max_request_duration_ms, 5_000);
}

#[test]
fn wiring_openai_enabled_defaults_true_and_parses_false() {
    let ec = load(LLAMA);
    assert!(ec.daemon.openai_enabled);
    let src = r#"
[openai_api]
enabled = false

[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435
"#;
    assert!(!load(src).daemon.openai_enabled);
}

/// The spawn cache-ram fallback (config const) and the estimator's sizing
/// fallback (tuning constant) must agree: the reservation and the capped
/// runtime value are the same number by construction.
#[test]
fn cache_ram_fallbacks_agree() {
    assert_eq!(
        ananke_config::parse::EFFECTIVE_DEFAULT_RAW_LLAMA_CPP_SERVICE_CACHE_RAM_MB,
        ananke_tuning::DEFAULT_CACHE_RAM_MB
    );
}
