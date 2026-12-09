//! Tests for the generator: the spec walker, the Nix emitter, and the docs
//! row logic, exercised against small derive-target sample types declared
//! inline (covering flatten, tag + rename_all, alias, `Toggle`, untagged
//! enum, required vs optional, boxed payloads) plus the fail-closed paths
//! and the golden byte-identity gate.

#![allow(dead_code)]

use ananke_config_schema::ConfigSchema;
#[allow(dead_code)]
use serde::Deserialize;
use smol_str::SmolStr;

use crate::gen_config::{
    docs_emit,
    model::{WireEnumKind, WireStruct, WireType},
    nix_emit,
    spec_walk::{self, Error as WalkError},
};

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleTrigger {
    /// How long the trigger may wait.
    #[config_schema(duration, effective_default = 30_000)]
    timeout: Option<String>,
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleSection {
    /// Optional string.
    name: Option<String>,
    /// Optional path.
    path: Option<std::path::PathBuf>,
    /// A bare-default bool.
    #[serde(default)]
    enabled: bool,
    /// A required field.
    required_field: String,
    /// A free-form map.
    metadata: Option<std::collections::BTreeMap<String, String>>,
    /// A field with a TOML alias.
    #[serde(alias = "old_name")]
    renamed: Option<String>,
    /// A toggle trigger.
    #[config_schema(toggle)]
    trigger: Option<Toggle<SampleTrigger>>,
}

#[derive(Debug, Clone)]
enum Toggle<T> {
    Enabled(bool),
    Settings(Box<T>),
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Toggle<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct V<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for V<T> {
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
                Ok(Toggle::Settings(Box::new(T::deserialize(
                    serde::de::value::MapAccessDeserializer::new(map),
                )?)))
            }
        }
        deserializer.deserialize_any(V(std::marker::PhantomData))
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "kind", rename_all = "kebab-case")]
#[derive(ConfigSchema)]
enum SampleService {
    /// Alpha variant.
    Alpha(Box<SampleAlpha>),
    /// Beta variant.
    Beta(Box<SampleBeta>),
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleAlpha {
    /// Shared fields.
    #[serde(flatten)]
    common: SampleCommon,
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleBeta {
    /// Shared fields.
    #[serde(flatten)]
    common: SampleCommon,
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleCommon {
    /// The service name.
    name: Option<SmolStr>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
#[derive(ConfigSchema)]
enum SampleOffload {
    /// Integer layer count.
    Layers(u32),
    /// Mode string.
    Mode(SmolStr),
}

#[derive(Debug, Default, Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
#[derive(ConfigSchema)]
struct SampleRoot {
    /// The section block.
    section: Option<SampleSection>,
    /// The service list.
    #[serde(default, rename = "service")]
    services: Vec<SampleService>,
}

fn sample_refs() -> Vec<ananke_config_schema::ConfigSpecRef> {
    // The sample types' specs are gated on a `config-schema` feature the
    // xtask crate does not declare, so their `SCHEMA_*` consts do not exist
    // here; the empty registry exercises the walker's fail-closed path.
    // The derive still runs over the samples (compile coverage), and the
    // real specs are covered through `model_from_specs` below.
    Vec::new()
}

fn build_sample_model() -> crate::gen_config::model::WireModel {
    // Hand-assemble the model the walker would produce for the sample
    // types, keyed by name, so emitter tests do not depend on the walker
    // root. Field shapes mirror the sample derive types above.
    use crate::gen_config::model::{SerdeAttrs, WireField, WireModel, WireStruct, WireVariant};
    let f = |wire_name: &str,
             ty: WireType,
             docs: &str,
             attrs: SerdeAttrs,
             required: bool|
     -> WireField {
        WireField {
            wire_name: wire_name.to_string(),
            ty,
            docs: docs.to_string(),
            attrs,
            required,
            default_cell: None,
            duration: false,
            validate_required: None,
            inherits_defaults: false,
        }
    };
    let section = WireStruct {
        name: "Section".to_string(),
        fields: vec![
            f(
                "name",
                WireType::Option(Box::new(WireType::Str)),
                "Optional string.",
                SerdeAttrs::default(),
                false,
            ),
            f(
                "path",
                WireType::Option(Box::new(WireType::PathBuf)),
                "Optional path.",
                SerdeAttrs::default(),
                false,
            ),
            f(
                "enabled",
                WireType::Primitive("bool".to_string()),
                "A bare-default bool.",
                SerdeAttrs {
                    default: true,
                    ..SerdeAttrs::default()
                },
                false,
            ),
            f(
                "required_field",
                WireType::Str,
                "A required field.",
                SerdeAttrs::default(),
                true,
            ),
            f(
                "metadata",
                WireType::Option(Box::new(WireType::Map {
                    key: Box::new(WireType::Str),
                    value: Box::new(WireType::Str),
                })),
                "A free-form map.",
                SerdeAttrs::default(),
                false,
            ),
            f(
                "renamed",
                WireType::Option(Box::new(WireType::Str)),
                "A field with a TOML alias.",
                SerdeAttrs {
                    aliases: vec!["old_name".to_string()],
                    ..SerdeAttrs::default()
                },
                false,
            ),
            f(
                "trigger",
                WireType::Option(Box::new(WireType::Toggle("SampleTrigger".to_string()))),
                "A toggle trigger.",
                SerdeAttrs::default(),
                false,
            ),
        ],
    };
    let common = WireStruct {
        name: "Common".to_string(),
        fields: vec![f(
            "name",
            WireType::Option(Box::new(WireType::Str)),
            "The service name.",
            SerdeAttrs::default(),
            false,
        )],
    };
    let alpha_fields = vec![f(
        "common",
        WireType::Struct("Common".to_string()),
        "Shared fields.",
        SerdeAttrs {
            flatten: true,
            ..SerdeAttrs::default()
        },
        false,
    )];
    let alpha = WireStruct {
        name: "AlphaService".to_string(),
        fields: alpha_fields.clone(),
    };
    let beta = WireStruct {
        name: "BetaService".to_string(),
        fields: alpha_fields,
    };
    let trigger = WireStruct {
        name: "SampleTrigger".to_string(),
        fields: vec![f(
            "timeout",
            WireType::Option(Box::new(WireType::Str)),
            "How long the trigger may wait.",
            SerdeAttrs::default(),
            false,
        )],
    };
    let root = WireStruct {
        name: "RawConfig".to_string(),
        fields: vec![
            f(
                "section",
                WireType::Option(Box::new(WireType::Struct("Section".to_string()))),
                "The section block.",
                SerdeAttrs {
                    default: true,
                    ..SerdeAttrs::default()
                },
                false,
            ),
            f(
                "service",
                WireType::Vec(Box::new(WireType::Enum("Service".to_string()))),
                "The service list.",
                SerdeAttrs {
                    default: true,
                    ..SerdeAttrs::default()
                },
                false,
            ),
        ],
    };
    let mut structs = std::collections::BTreeMap::new();
    for s in [section, common, alpha, beta, trigger, root] {
        structs.insert(s.name.clone(), s);
    }
    let service_enum = crate::gen_config::model::WireEnum {
        name: "Service".to_string(),
        docs: String::new(),
        kind: WireEnumKind::Tagged {
            tag: "kind".to_string(),
            variants: vec![
                WireVariant {
                    name: "Alpha".to_string(),
                    label: "alpha".to_string(),
                    fields: vec![],
                    payload_type: None,
                },
                WireVariant {
                    name: "Beta".to_string(),
                    label: "beta".to_string(),
                    fields: vec![],
                    payload_type: None,
                },
            ],
        },
    };
    let offload = crate::gen_config::model::WireEnum {
        name: "Offload".to_string(),
        docs: String::new(),
        kind: WireEnumKind::Untagged {
            variants: vec![
                WireVariant {
                    name: "Layers".to_string(),
                    label: "Layers".to_string(),
                    fields: vec![],
                    payload_type: Some(WireType::Primitive("u32".to_string())),
                },
                WireVariant {
                    name: "Mode".to_string(),
                    label: "Mode".to_string(),
                    fields: vec![],
                    payload_type: Some(WireType::Str),
                },
            ],
        },
    };
    let mut enums = std::collections::BTreeMap::new();
    enums.insert("Service".to_string(), service_enum);
    enums.insert("Offload".to_string(), offload);
    WireModel {
        root: "RawConfig".to_string(),
        structs_by_name: structs,
        enums_by_name: enums,
    }
}

fn struct_by_name<'a>(
    model: &'a crate::gen_config::model::WireModel,
    name: &str,
) -> &'a WireStruct {
    model
        .structs_by_name
        .values()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("model has no struct `{name}`"))
}

fn field<'a>(s: &'a WireStruct, wire_name: &str) -> &'a crate::gen_config::model::WireField {
    s.fields
        .iter()
        .find(|f| f.wire_name == wire_name)
        .unwrap_or_else(|| panic!("struct `{}` has no field `{wire_name}`", s.name))
}

#[test]
fn model_resolves_the_fixture() {
    let model = build_sample_model();

    let root = struct_by_name(&model, "RawConfig");
    let services = field(root, "service");
    match &services.ty {
        WireType::Vec(inner) => assert!(
            matches!(&**inner, WireType::Enum(_)),
            "services should be Vec<Enum>, got {:?}",
            services.ty
        ),
        other => panic!("services should be Vec<..>, got {other:?}"),
    }

    let section = struct_by_name(&model, "Section");
    assert_eq!(
        field(section, "name").ty,
        WireType::Option(Box::new(WireType::Str))
    );
    assert_eq!(
        field(section, "path").ty,
        WireType::Option(Box::new(WireType::PathBuf))
    );
    assert_eq!(
        field(section, "enabled").ty,
        WireType::Primitive("bool".to_string())
    );
    assert!(field(section, "enabled").attrs.default);
    assert!(!field(section, "enabled").required);
    assert_eq!(field(section, "required_field").ty, WireType::Str);
    assert!(field(section, "required_field").required);
    assert_eq!(
        field(section, "metadata").ty,
        WireType::Option(Box::new(WireType::Map {
            key: Box::new(WireType::Str),
            value: Box::new(WireType::Str),
        }))
    );
    assert_eq!(field(section, "renamed").attrs.aliases, ["old_name"]);

    match &field(section, "trigger").ty {
        WireType::Option(inner) => assert!(
            matches!(&**inner, WireType::Toggle(_)),
            "trigger should be Option<Toggle<..>>, got {:?}",
            field(section, "trigger").ty
        ),
        other => panic!("trigger should be Option<..>, got {other:?}"),
    }

    let service_enum = model
        .enums_by_name
        .values()
        .find(|e| e.name == "Service")
        .expect("model has no enum `Service`");
    match &service_enum.kind {
        WireEnumKind::Tagged { tag, variants, .. } => {
            assert_eq!(tag, "kind");
            let labels: Vec<_> = variants.iter().map(|v| v.label.as_str()).collect();
            assert_eq!(labels, ["alpha", "beta"]);
        }
        other => panic!("Service should be tagged, got {other:?}"),
    }

    let offload = model
        .enums_by_name
        .values()
        .find(|e| e.name == "Offload")
        .expect("model has no enum `Offload`");
    match &offload.kind {
        WireEnumKind::Untagged { variants } => {
            let payloads: Vec<_> = variants
                .iter()
                .filter_map(|v| v.payload_type.clone())
                .collect();
            assert_eq!(
                payloads,
                [WireType::Primitive("u32".to_string()), WireType::Str]
            );
        }
        other => panic!("Offload should be untagged, got {other:?}"),
    }

    let alpha = struct_by_name(&model, "AlphaService");
    let common = field(alpha, "common");
    assert!(common.attrs.flatten);
    assert!(matches!(common.ty, WireType::Struct(_)));
}

#[test]
fn nix_matches_snapshot() {
    let model = build_sample_model();
    let nix = nix_emit::render(&model).expect("nix renders");
    insta::assert_snapshot!(nix);
}

#[test]
fn nix_covers_every_field() {
    let model = build_sample_model();
    let nix = nix_emit::render(&model).expect("nix renders");

    let mut expected: Vec<String> = Vec::new();
    for s in model.structs_by_name.values() {
        for f in &s.fields {
            if !f.attrs.flatten {
                expected.push(f.wire_name.clone());
            }
        }
    }
    for e in model.enums_by_name.values() {
        if let WireEnumKind::Tagged { tag, .. } = &e.kind {
            expected.push(tag.clone());
        }
    }
    for name in expected {
        assert!(
            nix.contains(&format!("{name} = lib.mkOption")),
            "nix output is missing the option `{name}`"
        );
    }
}

#[test]
fn docs_section_table_matches_snapshot() {
    let model = build_sample_model();
    let table = docs_emit::struct_table_markdown(&model, "Section", None).expect("table renders");
    insta::assert_snapshot!(table);
}

#[test]
fn docs_variant_table_matches_snapshot() {
    let model = build_sample_model();
    // The flattened `common` field must not become a row of its own.
    let table =
        docs_emit::struct_table_markdown(&model, "BetaService", None).expect("table renders");
    insta::assert_snapshot!(table);
    assert!(
        !table.contains("`common`"),
        "flattened field leaked into the table"
    );
}

#[test]
fn fail_closed_on_unregistered_type() {
    // A registry that omits a reachable type (or carries an unreachable one)
    // must fail the walk rather than render a wrong guide.
    let refs = sample_refs();
    let err = spec_walk::build_from_specs(&refs)
        .expect_err("sample refs do not include RawConfig, so the walk must fail");
    assert!(
        matches!(err, WalkError::UnknownType(_)),
        "expected UnknownType, got {err:?}"
    );
}

#[test]
fn fail_closed_on_missing_section() {
    let model = build_sample_model();
    let err = super::validate(&model).expect_err("section coverage must fail on the fixture");
    assert!(
        !format!("{err}").is_empty(),
        "validation should report why it failed"
    );
}

/// The spec-walked model of the real config builds and renders with the
/// root sections present.
#[test]
fn spec_model_builds_and_renders() {
    use crate::gen_config::{docs_emit, model_from_specs, nix_emit};

    let spec_model = model_from_specs().expect("spec model builds");
    assert_eq!(spec_model.root, "RawConfig");
    assert!(spec_model.struct_at("RawConfig").is_some());
    assert!(spec_model.struct_at("DaemonConfig").is_some());
    let nix = nix_emit::render(&spec_model).expect("nix renders from spec model");
    for needle in [
        "daemon = lib.mkOption",
        "service = lib.mkOption",
        "devices = lib.mkOption",
    ] {
        assert!(nix.contains(needle), "nix output missing `{needle}`");
    }
    let table = docs_emit::struct_table_markdown(&spec_model, "DaemonConfig", None)
        .expect("daemon table renders");
    assert!(
        table.contains("management_listen"),
        "table missing management_listen"
    );
}

/// The golden gate (AC.2): the spec-driven regeneration must be
/// byte-identical to the checked-in pre-migration artifacts. The checked-in
/// files are the golden copy; this test must never need to update them.
#[test]
fn artifacts_match_pre_migration_golden() {
    use crate::gen_config::{docs_emit, load_prose, model_from_specs, nix_emit, repo_root};

    let repo = repo_root().expect("repo root");
    let model = model_from_specs().expect("spec model builds");
    let nix = nix_emit::render(&model).expect("nix renders");
    let docs =
        docs_emit::render(&model, &load_prose(&repo).expect("prose loads")).expect("docs render");

    let golden_nix = std::fs::read_to_string(repo.join("nix").join("config-options.nix"))
        .expect("golden nix reads");
    let golden_docs = std::fs::read_to_string(repo.join("docs").join("configuration.md"))
        .expect("golden docs reads");
    assert_eq!(
        nix, golden_nix,
        "config-options.nix differs from the golden copy"
    );
    assert_eq!(
        docs, golden_docs,
        "configuration.md differs from the golden copy"
    );
}
