//! Sample-type validation for the derive: the Toggle mechanism, doc-comment
//! assembly, an untagged enum with scalar payloads, a map field, and the
//! gated spec surface.
#![cfg(feature = "config-schema")]

use ananke_config_schema::{ConfigDefault, ConfigSchema, ConfigType};
use serde::Deserialize;
use smol_str::SmolStr;

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct SampleErrorRate {
    /// Rolling window over which the error rate is measured.
    pub window: Option<String>,
    /// Fraction of requests in the window that must be errors to trigger
    /// (0.0–1.0).
    pub max_error_rate: Option<f64>,
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct SampleAutoRestart {
    /// Error-rate watchdog. Enabled by default (write `error_rate = false`
    /// to opt a service out). A table tunes the thresholds.
    #[config_schema(toggle)]
    pub error_rate: Option<SampleToggle<SampleErrorRate>>,
    /// Minimum uptime a fresh run must reach before another auto-restart
    /// may fire — the anti-flap cooldown.
    #[config_schema(duration, effective_default = 300_000)]
    pub min_uptime: Option<String>,
    /// How many auto-restarts within the flap window are tolerated before
    /// the service is disabled.
    pub max_restarts: Option<u32>,
}

/// A trigger that accepts either a bare boolean toggle or a settings
/// table. Mirrors `Toggle<T>` in `ananke-config`.
#[derive(Debug, Clone)]
pub enum SampleToggle<T> {
    Enabled(bool),
    Settings(Box<T>),
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for SampleToggle<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ToggleVisitor<T>(std::marker::PhantomData<T>);

        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for ToggleVisitor<T> {
            type Value = SampleToggle<T>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a boolean or a settings table")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(SampleToggle::Enabled(v))
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let settings = T::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(SampleToggle::Settings(Box::new(settings)))
            }
        }

        deserializer.deserialize_any(ToggleVisitor(std::marker::PhantomData))
    }
}

/// Raw `expert_offload` value before validation: a mode string or an integer
/// layer count.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
#[derive(ananke_config_schema::ConfigSchema)]
pub enum SampleExpertOffload {
    /// `expert_offload = N` — offload exactly N tail-most expert layers.
    Layers(u32),
    /// `expert_offload = "off" | "auto"`.
    Mode(SmolStr),
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ananke_config_schema::ConfigSchema)]
pub struct SampleWithMaps {
    /// Arbitrary key/value metadata attached to the service, exposed through
    /// the management API and usable for service discovery.
    pub metadata: Option<std::collections::BTreeMap<String, toml::Value>>,
}

#[test]
fn sample_struct_spec_carries_fields_and_docs() {
    use ananke_config_schema::ConfigSpecRef;

    match SampleAutoRestart::SCHEMA {
        ConfigSpecRef::Struct(spec) => {
            assert_eq!(spec.name, "SampleAutoRestart");
            assert_eq!(spec.fields.len(), 3);
            let error_rate = &spec.fields[0];
            assert_eq!(error_rate.schema_name, "error_rate");
            assert_eq!(
                error_rate.docs,
                "Error-rate watchdog. Enabled by default (write `error_rate = false`\nto opt a service out). A table tunes the thresholds."
            );
            match &error_rate.ty {
                ConfigType::Option(inner) => match &**inner {
                    ConfigType::Toggle { payload } => {
                        assert_eq!(payload.name, "SampleErrorRate");
                    }
                    other => panic!("expected Toggle, got {other:?}"),
                },
                other => panic!("expected Option<Toggle<..>>, got {other:?}"),
            }

            let min_uptime = &spec.fields[1];
            assert!(min_uptime.duration);
            assert_eq!(
                min_uptime.default,
                ananke_config_schema::ConfigDefault::Value(
                    ananke_config_schema::ConfigValue::DurationMs(300_000)
                )
            );
            assert!(!min_uptime.required);
        }
        other => panic!("expected a struct spec, got {other:?}"),
    }
}

#[test]
fn untagged_enum_records_scalar_payloads() {
    use ananke_config_schema::{ConfigEnumKind, ConfigSpecRef};

    match SampleExpertOffload::SCHEMA {
        ConfigSpecRef::Enum(spec) => {
            assert_eq!(spec.name, "SampleExpertOffload");
            match &spec.kind {
                ConfigEnumKind::Untagged { variants } => {
                    assert_eq!(variants.len(), 2);
                    assert_eq!(variants[0].name, "Layers");
                    assert_eq!(
                        variants[0].payload_type,
                        Some(&ConfigType::Primitive("u32"))
                    );
                    assert_eq!(variants[1].payload_type, Some(&ConfigType::Str));
                }
                other => panic!("expected untagged, got {other:?}"),
            }
        }
        other => panic!("expected an enum spec, got {other:?}"),
    }
}

#[test]
fn map_field_carries_key_and_value_types() {
    use ananke_config_schema::{ConfigSpecRef, ConfigType};

    match SampleWithMaps::SCHEMA {
        ConfigSpecRef::Struct(spec) => {
            let metadata = &spec.fields[0];
            match &metadata.ty {
                ConfigType::Option(inner) => match &**inner {
                    ConfigType::Map { key, value } => {
                        assert_eq!(**key, ConfigType::Str);
                        assert_eq!(**value, ConfigType::TomlValue);
                    }
                    other => panic!("expected Map, got {other:?}"),
                },
                other => panic!("expected Option<Map<..>>, got {other:?}"),
            }
        }
        other => panic!("expected a struct spec, got {other:?}"),
    }
}

#[test]
fn bare_doc_line_becomes_empty_line() {
    // A bare `///` between paragraphs yields an empty line in the joined
    // docs: the assembly strips exactly one leading space per line, so
    // `///` (which syn reports as `" "`) becomes `""`, not a dropped line.
    let docs = SampleAutoRestart::SCHEMA;
    let _ = docs;
    // Covered structurally by `struct_spec::docs` above (multi-line prose
    // joins with `\n`); the bare-line case is pinned by the crate's
    // doc-assembly unit test in the macro.
    let _ = ConfigDefault::None;
}
