//! Fixture-driven tests for the generator: the model builder, the Nix
//! emitter, and the docs row logic, exercised against checked-in rustdoc JSON
//! from a synthetic crate that covers the wire format's tricky corners
//! (flatten, tag + rename_all, alias, `Toggle`, untagged enum, required vs
//! optional, boxed payloads), plus the fail-closed paths.

use crate::gen_config::{
    docs_emit,
    model::{self, WireEnumKind, WireStruct, WireType},
    nix_emit, sidecar,
};

const WIRE_FORMAT: &str = include_str!("fixtures/wire_format.json");
const UNMAPPED_TYPE: &str = include_str!("fixtures/unmapped_type.json");

fn build(json: &str) -> model::WireModel {
    let krate: rustdoc_types::Crate = serde_json::from_str(json).expect("fixture deserializes");
    model::build(&krate).expect("model builds")
}

fn struct_by_name<'a>(model: &'a model::WireModel, name: &str) -> &'a WireStruct {
    model
        .structs
        .values()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("fixture model has no struct `{name}`"))
}

fn field<'a>(s: &'a WireStruct, wire_name: &str) -> &'a model::WireField {
    s.fields
        .iter()
        .find(|f| f.wire_name == wire_name)
        .unwrap_or_else(|| panic!("struct `{}` has no field `{wire_name}`", s.name))
}

#[test]
fn model_resolves_the_fixture() {
    let model = build(WIRE_FORMAT);

    // The root is found through the path index and its renamed field is the
    // canonical `service` key over a list of the tagged enum.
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

    // Leaf-type resolution.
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
    // The alias is parsed but the canonical key is the field name.
    assert_eq!(field(section, "renamed").attrs.aliases, ["old_name"]);

    // `Toggle<T>` is special-cased by name to the settings struct.
    match &field(section, "trigger").ty {
        WireType::Option(inner) => assert!(
            matches!(&**inner, WireType::Toggle(_)),
            "trigger should be Option<Toggle<..>>, got {:?}",
            field(section, "trigger").ty
        ),
        other => panic!("trigger should be Option<..>, got {other:?}"),
    }

    // The tagged enum: tag key, kebab-case labels, boxed payload peeled.
    let service_enum = model
        .enums
        .values()
        .find(|e| e.name == "Service")
        .expect("fixture model has no enum `Service`");
    match &service_enum.kind {
        WireEnumKind::Tagged { tag, variants, .. } => {
            assert_eq!(tag, "kind");
            let labels: Vec<_> = variants.iter().map(|v| v.label.as_str()).collect();
            assert_eq!(labels, ["alpha", "beta"]);
        }
        other => panic!("Service should be tagged, got {other:?}"),
    }

    // The untagged enum records its payload types.
    let offload = model
        .enums
        .values()
        .find(|e| e.name == "Offload")
        .expect("fixture model has no enum `Offload`");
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

    // The flattened `common` field is marked, and its target resolved.
    let alpha = struct_by_name(&model, "AlphaService");
    let common = field(alpha, "common");
    assert!(common.attrs.flatten);
    assert!(matches!(common.ty, WireType::Struct(_)));
}

#[test]
fn nix_matches_snapshot() {
    let model = build(WIRE_FORMAT);
    let nix = nix_emit::render(&model).expect("nix renders");
    insta::assert_snapshot!(nix);
}

#[test]
fn nix_covers_every_field() {
    let model = build(WIRE_FORMAT);
    let nix = nix_emit::render(&model).expect("nix renders");

    // Every non-flattened field of every struct, plus every tagged enum's
    // discriminator, must surface as a Nix option.
    let mut expected: Vec<String> = Vec::new();
    for s in model.structs.values() {
        for f in &s.fields {
            if !f.attrs.flatten {
                expected.push(f.wire_name.clone());
            }
        }
    }
    for e in model.enums.values() {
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
    let model = build(WIRE_FORMAT);
    let table = docs_emit::struct_table_markdown(&model, "Section", None).expect("table renders");
    insta::assert_snapshot!(table);
}

#[test]
fn docs_variant_table_matches_snapshot() {
    let model = build(WIRE_FORMAT);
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
fn fail_closed_on_unmapped_type() {
    let json = UNMAPPED_TYPE;
    let krate: rustdoc_types::Crate = serde_json::from_str(json).expect("fixture deserializes");
    let err = model::build(&krate).expect_err("an unmapped field type must fail the build");
    assert!(
        format!("{err}").contains("unmapped"),
        "error should name the unmapped type, got: {err}"
    );
}

#[test]
fn fail_closed_on_sidecar_mismatch() {
    // The sidecar is tuned to the real wire format; running it against the
    // synthetic fixture must fail closed rather than render a wrong guide.
    let model = build(WIRE_FORMAT);
    let err =
        super::validate(&model).expect_err("sidecar validation must fail on a mismatched model");
    assert!(
        !format!("{err}").is_empty(),
        "validation should report why it failed"
    );
}

#[test]
fn sidecar_lookups_return_none_for_unknown_keys() {
    assert!(sidecar::validation_required("NoSuchStruct", "field").is_none());
    assert!(sidecar::serde_fn_default("no_such_fn").is_none());
    assert!(sidecar::validate_default("NoSuchStruct", "field").is_none());
    assert!(sidecar::section_of("NoSuchStruct").is_none());
    assert!(!sidecar::is_duration("NoSuchStruct", "field"));
    assert!(sidecar::resolve_const("NO_SUCH_CONST").is_none());
    assert!(sidecar::resolve_duration_ms("NO_SUCH_CONST").is_none());
}
