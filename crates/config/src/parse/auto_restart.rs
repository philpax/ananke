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
    /// Error-rate watchdog. `false` disables it; a table enables it and overrides
    /// individual thresholds.
    #[config_schema(doc_default = "on, with the defaults below")]
    pub error_rate: Option<Toggle<RawErrorRateSettings>>,
    /// Periodic restart. Absent or `false` disables it; a table (with an
    /// `interval`) enables it.
    #[config_schema(doc_default = "off")]
    pub periodic: Option<Toggle<RawPeriodicSettings>>,
    /// Time-to-first-token stall watchdog. `false` disables it; a table enables it
    /// and overrides the timeout. Catches a wedged child that accepts a streaming
    /// request but never emits a frame — a failure the error-rate watchdog cannot
    /// see, because the request never completes. Restarts only when the whole
    /// service has gone silent, so it never fights healthy concurrent traffic.
    #[config_schema(doc_default = "on, with the defaults below")]
    pub ttft_stall: Option<Toggle<RawTtftStallSettings>>,
    /// Generation-stall watchdog. Polls the child's `/metrics` progress counters
    /// and restarts when they stay flat while requests are in flight — the wedge
    /// `ttft_stall` cannot see, because non-streaming requests give the proxy
    /// nothing to watch. Needs the child's `--metrics` endpoint.
    #[config_schema(doc_default = "on for `llama-cpp` services, off for `command` services")]
    pub generation_stall: Option<Toggle<RawGenerationStallSettings>>,
    /// Speculative-decoding collapse watchdog. Fires when a run that previously
    /// accepted draft tokens stops accepting any across a full window of drafting
    /// requests, which indicates corrupted inference state (e.g. all-NaN logits)
    /// that still returns HTTP 200 and is invisible to the other watchdogs. On by
    /// default only when `spec_type` is set; an explicit per-service enable without
    /// `spec_type` is rejected.
    #[config_schema(doc_default = "on when `spec_type` is set, otherwise off")]
    pub spec_collapse: Option<Toggle<RawSpecCollapseSettings>>,
    /// Minimum uptime a fresh run must reach before an error-rate,
    /// generation-stall, or spec-collapse restart may fire — the anti-flap
    /// cooldown.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_MIN_UPTIME_MS)]
    pub min_uptime: Option<String>,
    /// Watchdog restarts (error-rate, stall, generation-stall, and spec-collapse)
    /// tolerated within `flap_window` before the service is disabled with reason
    /// `auto_restart_loop` instead of restarted again. Periodic restarts are
    /// intentional and do not count toward this cap. Also how many starts may fail
    /// within `flap_window` before the service is disabled, counted separately (see
    /// [Failed starts](#failed-starts)).
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MAX_RESTARTS)]
    pub max_restarts: Option<u32>,
    /// Sliding window over which restarts and failed starts are counted.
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
    /// Rolling window over which the error rate is measured. Scoped to the current
    /// run, so a fresh process starts from zero.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_WINDOW_MS)]
    pub window: Option<String>,
    /// Fraction of requests in the window that must be errors to trigger, in (0.0,
    /// 1.0].
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MAX_ERROR_RATE)]
    pub max_error_rate: Option<f64>,
    /// Minimum request count in the window before the ratio is trusted — stops a
    /// 2-of-2-failed service from restarting.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_MIN_REQUESTS)]
    pub min_requests: Option<u32>,
    /// How often the watchdog queries the metrics store.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_POLL_INTERVAL_MS)]
    pub poll_interval: Option<String>,
    /// Which HTTP statuses count as errors. `"5xx"` (server errors only) is the
    /// default because a 4xx is usually the client's fault, not the service's.
    /// `"4xx+5xx"` counts any status ≥ 400.
    #[config_schema(default = "5xx")]
    pub error_statuses: Option<SmolStr>,
}

/// `[service.auto_restart.ttft_stall]` settings. Only the timeout is tunable.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawTtftStallSettings {
    /// How long a streaming request may stay in-flight with no response frame
    /// before the service is restarted. A restart fires only if the *whole service*
    /// produced no frame in that window — a request merely queued behind a healthy
    /// generation does not trip it. Only streaming requests are watched
    /// (non-streaming and embeddings are bounded by `max_request_duration`
    /// instead). Does not gate on `min_uptime`; the flap cap still applies.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_TTFT_STALL_MS)]
    pub timeout: Option<String>,
}

/// `[service.auto_restart.generation_stall]` settings.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawGenerationStallSettings {
    /// How long the child's `/metrics` progress counters may stay flat, with at
    /// least one request in flight, before the service is restarted. Healthy
    /// prefill and decode both advance the counters every batch, so the default is
    /// unambiguous under load. An idle service (nothing in flight) never trips it.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_MS)]
    pub timeout: Option<String>,
    /// How often the child's `/metrics` endpoint is polled.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_GENERATION_STALL_POLL_MS)]
    pub poll_interval: Option<String>,
}

/// `[service.auto_restart.spec_collapse]` thresholds. Every field is
/// optional and falls back to a built-in default during validation.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawSpecCollapseSettings {
    /// Rolling window over which draft acceptance is measured, keyed on request
    /// completion time and scoped to the current run. Only requests that actually
    /// drafted (`draft_n > 0` in the engine's `timings`) count; a single accepted
    /// draft token anywhere in the window vetoes the restart.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_WINDOW_MS)]
    pub window: Option<String>,
    /// Minimum count of drafted tokens in the window before an all-zero acceptance
    /// is trusted. Counted in tokens rather than requests so that slow-arriving
    /// long generations — which draft thousands of tokens each — reach the floor on
    /// their own; one short unlucky generation stays under it.
    #[config_schema(default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_MIN_DRAFT_TOKENS)]
    pub min_draft_tokens: Option<u64>,
    /// How often the watchdog queries the metrics store.
    #[config_schema(duration, default = crate::docs::DEFAULT_AUTO_RESTART_SPEC_COLLAPSE_POLL_MS)]
    pub poll_interval: Option<String>,
}

/// `[service.auto_restart.periodic]` settings.
#[derive(Debug, Default, Deserialize, Clone, ConfigSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RawPeriodicSettings {
    /// How long a run may live before a periodic restart is due, measured from when
    /// it entered `Running`.
    #[config_schema(duration, doc_default = "*required*")]
    pub interval: Option<String>,
    /// How the restart is timed once the interval elapses. `immediate` drains and
    /// respawns at once (interrupting in-flight traffic gracefully). `on-idle`
    /// waits for a quiet window with no in-flight requests, then restarts — zero
    /// disruption, but may never fire under continuous load. `on-request` marks the
    /// run stale and lets the next request drive the restart, blocking that request
    /// on the fresh process; it guarantees the restart happens even under
    /// continuous load.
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
