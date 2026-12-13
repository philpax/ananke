//! Walk `ananke-config-schema` specs into the internal wire model the
//! emitters consume.
//!
//! The walker starts at `RawConfig`'s spec and follows nested
//! `ConfigType::Struct` / `Enum` / `Toggle` references by name, producing
//! a name-keyed `WireModel`: structs and enums keyed by type name (the
//! names are unique in the wire format). Doc comments
//! go through [`sanitize_docs`] verbatim, so byte-identity does not depend
//! on the walker.

use std::collections::BTreeMap;

use ananke_config_schema::{
    ConfigDefault, ConfigEnumKind, ConfigEnumSpec, ConfigFieldSpec, ConfigSpecRef,
    ConfigStructSpec, ConfigType, ConfigValue,
};

use crate::gen_config::model::{
    SerdeAttrs, WireEnum, WireEnumKind, WireField, WireModel, WireStruct, WireType, WireVariant,
};

/// The root type name the walker starts from.
pub const ROOT: &str = "RawConfig";

/// Errors the walker can fail with. Fail-closed: an unreachable registered
/// type, or a reachable type missing from its registry, is an error.
#[derive(Debug)]
pub enum Error {
    /// A spec reference names a type the registries do not contain.
    UnknownType(String),
    /// A registered type is unreachable from the root.
    UnreachableRegistered(String),
    /// A reachable type is missing from its module registry.
    MissingFromRegistry(String),
    /// A cycle in the type graph.
    Cycle(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownType(name) => {
                write!(f, "spec walker references unknown type `{name}`")
            }
            Self::UnreachableRegistered(name) => {
                write!(f, "registered type `{name}` is unreachable from `{ROOT}`")
            }
            Self::MissingFromRegistry(name) => {
                write!(
                    f,
                    "reachable type `{name}` is missing from its module registry"
                )
            }
            Self::Cycle(name) => write!(f, "cycle in the spec type graph at `{name}`"),
        }
    }
}

impl std::error::Error for Error {}

/// Build the wire model from specs.
///
/// `registries` is every item in every per-module `SCHEMA_TYPES` registry,
/// collected by the caller. The walker checks both directions against the
/// reachable set, so a registration mistake fails the run.
pub fn build_from_specs(registries: &[ConfigSpecRef]) -> Result<WireModel, Error> {
    let by_name: BTreeMap<&str, &ConfigSpecRef> =
        registries.iter().map(|r| (r.name(), r)).collect();
    let mut walker = Walker {
        by_name,
        structs: BTreeMap::new(),
        enums: BTreeMap::new(),
        stack: Vec::new(),
        reachable: std::collections::BTreeSet::new(),
    };
    walker.resolve_type_by_name(ROOT)?;
    // Registry checks (both directions).
    let registered: std::collections::BTreeSet<&str> = walker.by_name.keys().copied().collect();
    for name in &registered {
        if !walker.reachable.contains(*name) {
            return Err(Error::UnreachableRegistered((*name).to_string()));
        }
    }
    for name in &walker.reachable {
        if !registered.contains(name.as_str()) {
            return Err(Error::MissingFromRegistry(name.clone()));
        }
    }
    Ok(walker.model())
}

struct Walker<'a> {
    by_name: BTreeMap<&'a str, &'a ConfigSpecRef>,
    structs: BTreeMap<String, WireStruct>,
    enums: BTreeMap<String, WireEnum>,
    stack: Vec<String>,
    reachable: std::collections::BTreeSet<String>,
}

impl<'a> Walker<'a> {
    fn model(self) -> WireModel {
        WireModel {
            root: ROOT.to_string(),
            structs_by_name: self.structs,
            enums_by_name: self.enums,
        }
    }

    fn spec_of(&self, name: &str) -> Result<&'a ConfigSpecRef, Error> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| Error::UnknownType(name.to_string()))
    }

    fn resolve_type_by_name(&mut self, name: &str) -> Result<(), Error> {
        if self.structs.contains_key(name) || self.enums.contains_key(name) {
            self.reachable.insert(name.to_string());
            return Ok(());
        }
        if self.stack.iter().any(|s| s == name) {
            return Err(Error::Cycle(name.to_string()));
        }
        let spec = self.spec_of(name)?;
        self.reachable.insert(name.to_string());
        match spec {
            ConfigSpecRef::Struct(s) => self.resolve_struct(s),
            ConfigSpecRef::Enum(e) => self.resolve_enum(e),
        }
    }

    fn resolve_struct(&mut self, spec: &'static ConfigStructSpec) -> Result<(), Error> {
        let name = spec.name.to_string();
        self.reachable.insert(name.clone());
        if self.structs.contains_key(&name) {
            return Ok(());
        }
        self.stack.push(name.clone());
        let mut fields = Vec::with_capacity(spec.fields.len());
        for f in spec.fields {
            fields.push(self.resolve_field(spec.name, f)?);
        }
        self.stack.pop();
        self.structs
            .insert(name.clone(), WireStruct { name, fields });
        Ok(())
    }

    fn resolve_enum(&mut self, spec: &'static ConfigEnumSpec) -> Result<(), Error> {
        let name = spec.name.to_string();
        self.reachable.insert(name.clone());
        if self.enums.contains_key(&name) {
            return Ok(());
        }
        self.stack.push(name.clone());
        let kind = match &spec.kind {
            ConfigEnumKind::Untagged { variants } => WireEnumKind::Untagged {
                variants: self.resolve_variants(variants)?,
            },
            ConfigEnumKind::Tagged { tag, variants } => WireEnumKind::Tagged {
                tag: tag.to_string(),
                variants: self.resolve_variants(variants)?,
            },
            ConfigEnumKind::Plain { variants } => {
                let default_label = variants
                    .iter()
                    .find(|v| v.is_default)
                    .map(|v| v.label.to_string());
                WireEnumKind::Plain {
                    variants: self.resolve_variants(variants)?,
                    default_label,
                }
            }
        };
        self.stack.pop();
        self.enums.insert(
            name.clone(),
            WireEnum {
                name,
                docs: sanitize_docs(Some(spec.docs)),
                kind,
            },
        );
        Ok(())
    }

    fn resolve_variants(
        &mut self,
        variants: &[ananke_config_schema::ConfigVariant],
    ) -> Result<Vec<WireVariant>, Error> {
        let mut out = Vec::with_capacity(variants.len());
        for v in variants {
            out.push(self.resolve_variant(v)?);
        }
        Ok(out)
    }

    fn resolve_variant(
        &mut self,
        v: &ananke_config_schema::ConfigVariant,
    ) -> Result<WireVariant, Error> {
        let mut fields = Vec::new();
        if let Some(payload) = v.payload {
            self.resolve_struct(payload)?;
            if let Some(s) = self.structs.get(payload.name) {
                fields = s.fields.clone();
            }
        }
        let payload_type = match &v.payload_type {
            Some(t) => Some(self.wire_type(t)?),
            None => None,
        };
        Ok(WireVariant {
            name: v.name.to_string(),
            label: v.label.to_string(),
            fields,
            payload_type,
        })
    }

    fn resolve_field(
        &mut self,
        struct_name: &str,
        f: &'static ConfigFieldSpec,
    ) -> Result<WireField, Error> {
        let ty = self.wire_type(f.ty)?;
        let attrs = attrs_from_spec(f);
        Ok(WireField {
            wire_name: f.schema_name.to_string(),
            ty,
            docs: sanitize_docs(Some(f.docs)),
            required: f.required,
            attrs,
            default_cell: default_cell_for(struct_name, f),
            duration: f.duration,
            validate_required: f.validate_required.map(|s| s.to_string()),
            inherits_defaults: f.inherits_defaults,
        })
    }

    fn wire_type(&mut self, ty: &ConfigType) -> Result<WireType, Error> {
        Ok(match ty {
            ConfigType::Primitive(name) => WireType::Primitive((*name).to_string()),
            ConfigType::Str => WireType::Str,
            ConfigType::PathBuf => WireType::PathBuf,
            ConfigType::TomlValue => WireType::TomlValue,
            ConfigType::Option(inner) => WireType::Option(Box::new(self.wire_type(inner)?)),
            ConfigType::List(inner) => WireType::Vec(Box::new(self.wire_type(inner)?)),
            ConfigType::Map { key, value } => WireType::Map {
                key: Box::new(self.wire_type(key)?),
                value: Box::new(self.wire_type(value)?),
            },
            ConfigType::Struct(s) => {
                self.resolve_struct(s)?;
                WireType::Struct(s.name.to_string())
            }
            ConfigType::Enum(e) => {
                self.resolve_enum(e)?;
                WireType::Enum(e.name.to_string())
            }
            ConfigType::Toggle { payload } => {
                self.resolve_struct(payload)?;
                WireType::Toggle(payload.name.to_string())
            }
        })
    }
}

/// The serde surface of a spec field, for the emitters' mechanical checks
/// (flatten, bare-default bool rendering, optionality).
fn attrs_from_spec(f: &ConfigFieldSpec) -> SerdeAttrs {
    SerdeAttrs {
        flatten: f.flatten,
        aliases: f.aliases.iter().map(|s| s.to_string()).collect(),
        default: f.serde_default || matches!(f.default, ConfigDefault::SerdeBare),
        default_fn: if f.serde_default_fn || matches!(f.default, ConfigDefault::SerdeFn(_)) {
            Some(String::new())
        } else {
            None
        },
        ..SerdeAttrs::default()
    }
}

/// Render a field's Default cell from its spec default, mirroring the
/// precedence: validate-required, wire-required, serde-fn,
/// typed/doc default, bare-default bool, residual. Returns `None` when no
/// cell applies (the emitter then renders its residual).
fn default_cell_for(_struct_name: &str, f: &ConfigFieldSpec) -> Option<String> {
    if let Some(note) = f.validate_required {
        return Some(if note.is_empty() {
            "*required*".to_string()
        } else {
            format!("*required* {note}")
        });
    }
    if f.required {
        return Some("*required*".to_string());
    }
    let base = match &f.default {
        ConfigDefault::None => return None,
        ConfigDefault::SerdeBare => {
            // The bare-default-bool rule lives in the emitter (it needs the
            // type); here the cell is decided there.
            return None;
        }
        ConfigDefault::Doc(cell) => cell.to_string(),
        ConfigDefault::Value(v) => render_value(v, f),
        ConfigDefault::SerdeFn(fptr) => format!("`{}`", fptr()),
    };
    if f.inherits_defaults {
        return Some(format!("{base} (or `[defaults]` value)"));
    }
    Some(base)
}

/// Render a typed default value the way the docs render it: durations
/// through `fmt_duration_ms` backticked, strings backticked (with quotes
/// for the enum-string defaults such as `"on_demand"` — distinguished by
/// the field's type: see below), numbers and bools backticked.
fn render_value(v: &ConfigValue, f: &ConfigFieldSpec) -> String {
    match v {
        ConfigValue::DurationMs(ms) => format!("`{}`", ananke_config::docs::fmt_duration_ms(*ms)),
        ConfigValue::Str(s) => render_str_value(s, f),
        ConfigValue::Bool(b) => format!("`{b}`"),
        ConfigValue::Int(n) => format!("`{n}`"),
        ConfigValue::Float(x) => format!("`{x}`"),
    }
}

/// String defaults of enum-valued fields render with embedded
/// double quotes (`` `"on_demand"` ``) and plain string fields bare inside
/// backticks (`` `5xx` ``, `` `f16` ``, `` `docker` ``). The distinction is
/// purely structural: the field's type is an enum.
fn render_str_value(s: &str, f: &ConfigFieldSpec) -> String {
    let ty = f.ty;
    let inner = match ty {
        ConfigType::Option(inner) => *inner,
        other => other,
    };
    if matches!(inner, ConfigType::Enum(_)) {
        format!("`\"{s}\"`")
    } else {
        format!("`{s}`")
    }
}

/// Rewrite intra-doc links of the form `` [`X`] `` into plain code
/// spans `` `X` ``. The wire-format doc comments reference types this way
/// (e.g. `` [`RawAutoRestart`] ``), and neither emitter wants a link.
///
/// The byte-identity of the artifacts depends on this rewrite matching the
/// historical doc rendering exactly.
pub fn sanitize_docs(docs: Option<&str>) -> String {
    let Some(docs) = docs else {
        return String::new();
    };
    let mut out = String::with_capacity(docs.len());
    let mut rest = docs;
    while let Some(start) = rest.find("[`") {
        out.push_str(&rest[..start]);
        rest = &rest[start + 2..];
        // Scan to the closing backtick-bracket.
        match rest.find("`]") {
            Some(close) => {
                out.push('`');
                out.push_str(&rest[..close]);
                out.push('`');
                rest = &rest[close + 2..];
            }
            None => {
                // Unbalanced: emit the rest verbatim.
                out.push_str("[`");
                out.push_str(rest);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_intra_doc_links() {
        assert_eq!(
            sanitize_docs(Some("See [`RawAutoRestart`] and [`crate::SplitMode`].")),
            "See `RawAutoRestart` and `crate::SplitMode`."
        );
    }

    #[test]
    fn leaves_code_spans_alone() {
        // A TOML reference in a code span is not a link.
        assert_eq!(
            sanitize_docs(Some("The `[service.tracking]` block.")),
            "The `[service.tracking]` block."
        );
    }
}
