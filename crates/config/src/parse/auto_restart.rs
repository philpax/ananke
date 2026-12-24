//! The `[service.auto_restart]` block: the policy table itself, the
//! boolean-or-settings `Toggle` it is built from, and each trigger's
//! settings table.

use ananke_config_schema::{ConfigSchema, ConfigType};
use serde::Deserialize;
use smol_str::SmolStr;

/// `[service.auto_restart]` block. Opt-in self-healing for a `Running`
/// service that is alive but degraded. Two independent triggers, both
/// feeding the existing drain → respawn cycle; guardrails below bound
/// the churn.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawAutoRestart {
    /// Restart when too many requests fail.
    #[config_schema(doc_default = "on, with the defaults below")]
    pub error_rate: Option<Toggle<RawErrorRateSettings>>,
    /// Restart after a fixed time.
    #[config_schema(doc_default = "off")]
    pub periodic: Option<Toggle<RawPeriodicSettings>>,
    /// Restart when streaming requests get no answer.
    #[config_schema(doc_default = "on, with the defaults below")]
    pub ttft_stall: Option<Toggle<RawTtftStallSettings>>,
    /// Restart when llama.cpp stops making progress on its requests. Needs its
    /// `/metrics` endpoint, which ananke turns on for a `llama-cpp` service unless
    /// `metrics = false`.
    #[config_schema(doc_default = "on for `llama-cpp` services, off for `command` services")]
    pub generation_stall: Option<Toggle<RawGenerationStallSettings>>,
    /// Restart when speculative decoding stops accepting any draft tokens. A
    /// service without `spec_type` cannot turn it on.
    #[config_schema(doc_default = "on when `spec_type` is set, otherwise off")]
    pub spec_collapse: Option<Toggle<RawSpecCollapseSettings>>,
    /// How long a service has to run before `error_rate`, `generation_stall`, or
    /// `spec_collapse` may restart it.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_MIN_UPTIME_MS)]
    pub min_uptime: Option<String>,
    /// How many restarts the watchdogs may make within `flap_window`. The next one
    /// disables the service instead, with the reason `auto_restart_loop`. Periodic
    /// restarts do not count.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MAX_RESTARTS)]
    pub max_restarts: Option<u32>,
    /// The time over which `max_restarts` is counted.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_FLAP_WINDOW_MS)]
    pub flap_window: Option<String>,
}

/// A trigger that accepts either a bare boolean toggle or a settings
/// table. `true` (or an empty table) means "enabled with defaults";
/// `false` means "disabled". A populated table both enables the trigger
/// and overrides individual thresholds.
///
/// Deserialized by hand rather than `#[serde(untagged)]` so the inner
/// settings struct's `deny_unknown_fields` is honoured — untagged enums
/// silently drop unknown keys, which would let a typo'd threshold pass.
#[derive(Debug, Clone)]
pub enum Toggle<T> {
    /// Bare boolean form: `true` enables with defaults, `false` disables.
    Enabled(bool),
    /// Settings-table form: enables the trigger and overrides thresholds.
    Settings(Box<T>),
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Toggle<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ToggleVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for ToggleVisitor<T> {
            type Value = Toggle<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a boolean or a settings table")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(Toggle::Enabled(v))
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let settings = T::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(Toggle::Settings(Box::new(settings)))
            }
        }

        deserializer.deserialize_any(ToggleVisitor(std::marker::PhantomData))
    }
}

impl<T: ConfigSchema> ConfigSchema for Toggle<T> {
    type Default = T::Default;
    const TYPE: ConfigType = ConfigType::Toggle(&T::TYPE);
}

/// `[service.auto_restart.error_rate]` thresholds. Every field is optional
/// and falls back to a built-in default during validation.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawErrorRateSettings {
    /// How far back to look, within the current run.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_WINDOW_MS)]
    pub window: Option<String>,
    /// The share of requests that have to fail: more than 0, and at most 1.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MAX_ERROR_RATE)]
    pub max_error_rate: Option<f64>,
    /// How many requests the window needs before the share means anything.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MIN_REQUESTS)]
    pub min_requests: Option<u32>,
    /// Time between checks.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_POLL_INTERVAL_MS)]
    pub poll_interval: Option<String>,
    /// Which HTTP statuses count as failures: `"5xx"` or `"4xx+5xx"`.
    #[config_schema(default = "5xx")]
    pub error_statuses: Option<SmolStr>,
}

/// `[service.auto_restart.ttft_stall]` settings. Only the timeout is tunable.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawTtftStallSettings {
    /// How long a streaming request may wait while the whole service sends nothing.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_TTFT_STALL_MS)]
    pub timeout: Option<String>,
}

/// `[service.auto_restart.generation_stall]` settings.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawGenerationStallSettings {
    /// How long the counters may stand still while a request is in flight.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_MS)]
    pub timeout: Option<String>,
    /// Time between checks.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_POLL_MS)]
    pub poll_interval: Option<String>,
}

/// `[service.auto_restart.spec_collapse]` thresholds. Every field is
/// optional and falls back to a built-in default during validation.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawSpecCollapseSettings {
    /// How far back to look, within the current run, by when each request ended.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_WINDOW_MS)]
    pub window: Option<String>,
    /// How many draft tokens the window needs before the absence of accepted ones
    /// means anything.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_MIN_DRAFT_TOKENS)]
    pub min_draft_tokens: Option<u64>,
    /// Time between checks.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_POLL_MS)]
    pub poll_interval: Option<String>,
}

/// `[service.auto_restart.periodic]` settings.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawPeriodicSettings {
    /// How long the service runs, once it is ready, before a restart is due.
    #[config_schema(duration, doc_default = "*required*")]
    pub interval: Option<String>,
    /// When to restart after that. `"immediate"` finishes the requests in flight and
    /// restarts. `"on-idle"` waits until there are none, which may never happen on a
    /// busy service. `"on-request"` restarts for the next request, which waits for
    /// the new process.
    #[config_schema(default = "on-request")]
    pub mode: Option<SmolStr>,
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::parse::parse_toml;

    #[test]
    fn parses_auto_restart_block() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
min_uptime = "10m"
max_restarts = 5
flap_window = "1h"
error_rate = { window = "2m", max_error_rate = 0.6, min_requests = 30, error_statuses = "4xx+5xx" }
periodic = { interval = "6h", mode = "on-idle" }
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let ar = cfg.services[0].common().auto_restart.as_ref().unwrap();
        assert_eq!(ar.min_uptime.as_deref(), Some("10m"));
        assert_eq!(ar.max_restarts, Some(5));
        let Some(Toggle::Settings(er)) = &ar.error_rate else {
            panic!("expected error_rate settings table");
        };
        assert_eq!(er.window.as_deref(), Some("2m"));
        assert_eq!(er.max_error_rate, Some(0.6));
        assert_eq!(er.error_statuses.as_deref(), Some("4xx+5xx"));
        let Some(Toggle::Settings(p)) = &ar.periodic else {
            panic!("expected periodic settings table");
        };
        assert_eq!(p.interval.as_deref(), Some("6h"));
        assert_eq!(p.mode.as_deref(), Some("on-idle"));
    }
    #[test]
    fn parses_error_rate_bool_toggle() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
error_rate = false
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let ar = cfg.services[0].common().auto_restart.as_ref().unwrap();
        assert!(matches!(ar.error_rate, Some(Toggle::Enabled(false))));
    }
    #[test]
    fn parses_ttft_stall_bool_toggle() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
ttft_stall = false
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let ar = cfg.services[0].common().auto_restart.as_ref().unwrap();
        assert!(matches!(ar.ttft_stall, Some(Toggle::Enabled(false))));
    }
    #[test]
    fn ttft_stall_table_rejects_unknown_field() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
ttft_stall = { timeuot = "90s" }
"#;
        let err = parse_toml(toml, Path::new("/tmp/c.toml"));
        assert!(
            err.is_err(),
            "expected parse error for typo'd ttft_stall field, got {:?}",
            err.ok()
        );
    }
    #[test]
    fn parses_generation_stall_bool_toggle() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
generation_stall = false
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let ar = cfg.services[0].common().auto_restart.as_ref().unwrap();
        assert!(matches!(ar.generation_stall, Some(Toggle::Enabled(false))));
    }
    #[test]
    fn parses_generation_stall_settings_table() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
generation_stall = { timeout = "2m", poll_interval = "10s" }
"#;
        let cfg = parse_toml(toml, Path::new("/tmp/c.toml")).unwrap();
        let ar = cfg.services[0].common().auto_restart.as_ref().unwrap();
        let Some(Toggle::Settings(gs)) = &ar.generation_stall else {
            panic!("expected generation_stall settings table");
        };
        assert_eq!(gs.timeout.as_deref(), Some("2m"));
        assert_eq!(gs.poll_interval.as_deref(), Some("10s"));
    }
    #[test]
    fn generation_stall_table_rejects_unknown_field() {
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
generation_stall = { timeuot = "2m" }
"#;
        let err = parse_toml(toml, Path::new("/tmp/c.toml"));
        assert!(
            err.is_err(),
            "expected parse error for typo'd generation_stall field, got {:?}",
            err.ok()
        );
    }
    #[test]
    fn auto_restart_table_rejects_unknown_field() {
        // The custom `Toggle` deserialize must honour the settings struct's
        // deny_unknown_fields — a plain `#[serde(untagged)]` enum would
        // silently drop this typo.
        let toml = r#"
[[service]]
name = "demo"
template = "llama-cpp"
model = "/m/x.gguf"
port = 11435

[service.auto_restart]
error_rate = { windwo = "2m" }
"#;
        let err = parse_toml(toml, Path::new("/tmp/c.toml"));
        assert!(
            err.is_err(),
            "expected parse error for typo'd error_rate field, got {:?}",
            err.ok()
        );
    }
}
