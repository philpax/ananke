//! Resolve the config wire format into a language-independent model.
//!
//! The input is the rustdoc JSON for `ananke-config`; the output is a tree of
//! structs, enums, and fields keyed by the items rustdoc resolved, carrying
//! everything the two emitters need: canonical TOML keys (post-`rename`),
//! serde attributes, doc comments, and the required-vs-optional distinction.
//!
//! Resolution walks outward from `RawConfig` and follows every
//! `resolved_path.id` rustdoc produced, never a bare name. The validated tree
//! (`validate::*`) reuses names the parse tree also has — `Command`,
//! `LlamaCpp`, `Host` each appear as variants in more than one enum — so a
//! name-based lookup could silently pick the wrong item. The resolved ids are
//! the resolver's own answer and are exact by construction.

use std::collections::BTreeMap;

use rustdoc_types::{
    Crate, GenericArg, GenericArgs, Id, Item, ItemEnum, Path, StructKind, Type, VariantKind,
};

use crate::gen_config::serde_attrs::{self, SerdeAttrs};

/// The rustdoc format version this generator's `rustdoc-types` targets. A
/// mismatch means the toolchain's rustdoc emits a shape this crate cannot
/// read; the guard in `mod.rs` fails loudly rather than misreading.
pub const SUPPORTED_FORMAT_VERSION: u32 = 61;

/// The resolved wire format, keyed by rustdoc item id.
#[derive(Debug)]
pub struct WireModel {
    /// The `RawConfig` root struct id.
    pub root: Id,
    /// Every reachable struct, by id.
    pub structs: BTreeMap<Id, WireStruct>,
    /// Every reachable enum, by id.
    pub enums: BTreeMap<Id, WireEnum>,
}

impl WireModel {
    /// A struct by id, or `None`.
    pub fn struct_at(&self, id: Id) -> Option<&WireStruct> {
        self.structs.get(&id)
    }

    /// An enum by id, or `None`.
    pub fn enum_at(&self, id: Id) -> Option<&WireEnum> {
        self.enums.get(&id)
    }
}

/// A resolved struct: its fields plus the serde surface rustdoc recorded.
#[derive(Debug)]
pub struct WireStruct {
    /// The item's simple name (e.g. `DaemonConfig`).
    pub name: String,
    pub fields: Vec<WireField>,
}

/// A resolved enum: tagged (with a discriminator) or untagged.
#[derive(Debug)]
pub struct WireEnum {
    pub name: String,
    pub docs: String,
    pub kind: WireEnumKind,
}

#[derive(Debug)]
pub enum WireEnumKind {
    /// `#[serde(tag = "<key>", rename_all = "<case>")]`: the discriminator key
    /// plus one variant per member.
    Tagged {
        tag: String,
        variants: Vec<WireVariant>,
    },
    /// `#[serde(untagged)]`: no discriminator, variants tried in order.
    Untagged { variants: Vec<WireVariant> },
}

/// One enum variant and its payload fields.
#[derive(Debug)]
pub struct WireVariant {
    /// The variant's Rust name (e.g. `LlamaCpp`).
    pub name: String,
    /// The tag value serde matches, after applying `rename_all`.
    pub label: String,
    /// The payload's fields. A tuple variant `Foo(Bar)` yields `Bar`'s fields;
    /// a plain variant yields none. `Box` wrappers are peeled.
    pub fields: Vec<WireField>,
    /// The payload type when it is not a struct (an untagged enum's
    /// `Layers(u32)` / `Mode(SmolStr)` members), for the `oneOf` mapping.
    pub payload_type: Option<WireType>,
}

/// A resolved struct field.
#[derive(Debug, Clone)]
pub struct WireField {
    /// The canonical TOML key: `rename` when present, else the field name.
    pub wire_name: String,
    pub ty: WireType,
    /// Sanitized doc comment.
    pub docs: String,
    /// The field's serde attributes.
    pub attrs: SerdeAttrs,
    /// True when serde requires the key: not an `Option` and no `default`.
    pub required: bool,
}

/// A resolved field type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireType {
    /// A builtin: `bool`, `u16`, `u32`, `u64`, `usize`, `i32`, `f32`, `f64`.
    Primitive(String),
    /// `String` or `SmolStr` — both render as a string.
    Str,
    /// `PathBuf` — a path, rendered as a string with path semantics.
    PathBuf,
    /// `toml::Value` — an arbitrary TOML value.
    TomlValue,
    /// `Option<T>` — the field may be absent.
    Option(Box<WireType>),
    /// `Vec<T>` — a TOML array.
    Vec(Box<WireType>),
    /// `BTreeMap<K, V>` — a TOML table.
    Map {
        key: Box<WireType>,
        value: Box<WireType>,
    },
    /// A nested struct.
    Struct(Id),
    /// A nested enum (tagged or untagged).
    Enum(Id),
    /// `Toggle<T>` — a bool-or-settings-table trigger; `T` is the settings
    /// struct. Special-cased by name because its hand-written `Deserialize`
    /// carries no serde attributes for the parser to find.
    Toggle(Id),
}

impl WireType {
    /// True when the type is (or wraps) an `Option`, i.e. the field may be
    /// absent. Only the top level counts: `Option<Vec<T>>` is optional, but a
    /// bare `Vec<T>` is required unless a serde default says otherwise.
    pub fn is_option(&self) -> bool {
        matches!(self, WireType::Option(_))
    }
}

#[derive(Debug)]
pub enum Error {
    /// `RawConfig` was not found in the crate's path index.
    RootNotFound,
    /// A field type the mapping does not cover.
    UnmappedType(String),
    /// A serde attribute the parser does not understand.
    Serde(serde_attrs::Error),
    /// The type graph contains a cycle, which the config format does not.
    Cycle(String),
    /// An item id referenced by a resolved path is absent from the index.
    MissingItem(Id),
    /// A variant payload or generic argument had an unexpected shape.
    UnexpectedShape(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RootNotFound => {
                write!(
                    f,
                    "could not find `RawConfig` in the ananke-config crate index"
                )
            }
            Self::UnmappedType(ty) => {
                write!(
                    f,
                    "unmapped wire type `{ty}`: extend the type mapping to render it"
                )
            }
            Self::Serde(source) => write!(f, "{source}"),
            Self::Cycle(name) => write!(f, "cycle in the wire type graph at `{name}`"),
            Self::MissingItem(id) => write!(f, "resolved path references missing item {:?}", id.0),
            Self::UnexpectedShape(msg) => write!(f, "unexpected rustdoc shape: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_attrs::Error> for Error {
    fn from(source: serde_attrs::Error) -> Self {
        Self::Serde(source)
    }
}

/// Build the wire model from a deserialized rustdoc crate.
pub fn build(krate: &Crate) -> Result<WireModel, Error> {
    let local_crate = krate
        .index
        .get(&krate.root)
        .map(|item| item.crate_id)
        .ok_or(Error::RootNotFound)?;
    let root = find_root(krate)?;
    let mut resolver = Resolver {
        krate,
        local_crate,
        model: WireModel {
            root,
            structs: BTreeMap::new(),
            enums: BTreeMap::new(),
        },
        stack: Vec::new(),
    };
    resolver.resolve_struct(root)?;
    Ok(resolver.model)
}

/// Locate `RawConfig` through the crate's path index rather than a hardcoded
/// id: the id is an artifact of one rustdoc run and shifts with any edit.
fn find_root(krate: &Crate) -> Result<Id, Error> {
    let local_crate = krate
        .index
        .get(&krate.root)
        .map(|item| item.crate_id)
        .ok_or(Error::RootNotFound)?;
    for (id, summary) in &krate.paths {
        let Some(last) = summary.path.last() else {
            continue;
        };
        if last != "RawConfig" {
            continue;
        }
        if summary.crate_id != local_crate {
            continue;
        }
        let Some(item) = krate.index.get(id) else {
            continue;
        };
        if matches!(item.inner, ItemEnum::Struct(_)) {
            return Ok(*id);
        }
    }
    Err(Error::RootNotFound)
}

struct Resolver<'a> {
    krate: &'a Crate,
    local_crate: u32,
    model: WireModel,
    /// The struct/enum ids currently being resolved, for cycle detection.
    stack: Vec<Id>,
}

impl<'a> Resolver<'a> {
    fn item(&self, id: Id) -> Result<&'a Item, Error> {
        self.krate.index.get(&id).ok_or(Error::MissingItem(id))
    }

    fn resolve_struct(&mut self, id: Id) -> Result<(), Error> {
        if self.model.structs.contains_key(&id) {
            return Ok(());
        }
        if self.stack.contains(&id) {
            let name = self.item(id)?.name.clone().unwrap_or_default();
            return Err(Error::Cycle(name));
        }
        let item = self.item(id)?.clone();
        let ItemEnum::Struct(struct_def) = &item.inner else {
            return Err(Error::UnexpectedShape(format!(
                "item {:?} is not a struct",
                id.0
            )));
        };
        self.stack.push(id);
        let fields = match &struct_def.kind {
            StructKind::Plain { fields, .. } => {
                let mut out = Vec::with_capacity(fields.len());
                for &field_id in fields {
                    out.push(self.resolve_field(field_id)?);
                }
                out
            }
            other => {
                return Err(Error::UnexpectedShape(format!(
                    "struct `{}` has unexpected kind {other:?}",
                    item.name.as_deref().unwrap_or("?")
                )));
            }
        };
        self.stack.pop();
        // Validate the struct-level serde attributes even though the wire model
        // does not store them, so an unsupported attribute fails here.
        SerdeAttrs::from_attrs(&item.attrs)?;
        self.model.structs.insert(
            id,
            WireStruct {
                name: item.name.clone().unwrap_or_default(),
                fields,
            },
        );
        Ok(())
    }

    fn resolve_enum(&mut self, id: Id) -> Result<(), Error> {
        if self.model.enums.contains_key(&id) {
            return Ok(());
        }
        if self.stack.contains(&id) {
            let name = self.item(id)?.name.clone().unwrap_or_default();
            return Err(Error::Cycle(name));
        }
        let item = self.item(id)?.clone();
        let ItemEnum::Enum(enum_def) = &item.inner else {
            return Err(Error::UnexpectedShape(format!(
                "item {:?} is not an enum",
                id.0
            )));
        };
        self.stack.push(id);
        let attrs = SerdeAttrs::from_attrs(&item.attrs)?;
        let kind = if attrs.untagged {
            let variants = self.resolve_variants(&enum_def.variants)?;
            WireEnumKind::Untagged { variants }
        } else {
            let tag = attrs.tag.clone().ok_or_else(|| {
                Error::UnexpectedShape(format!(
                    "enum `{}` has no serde tag",
                    item.name.as_deref().unwrap_or("?")
                ))
            })?;
            let variants = self.resolve_variants(&enum_def.variants)?;
            // Apply `rename_all` to derive each variant's tag label.
            let variants = variants
                .into_iter()
                .map(|mut v| {
                    v.label = apply_rename_all(&v.name, attrs.rename_all.as_deref());
                    v
                })
                .collect();
            WireEnumKind::Tagged { tag, variants }
        };
        self.stack.pop();
        self.model.enums.insert(
            id,
            WireEnum {
                name: item.name.clone().unwrap_or_default(),
                docs: sanitize_docs(item.docs.as_deref()),
                kind,
            },
        );
        Ok(())
    }

    fn resolve_variants(&mut self, variant_ids: &[Id]) -> Result<Vec<WireVariant>, Error> {
        let mut out = Vec::with_capacity(variant_ids.len());
        for &variant_id in variant_ids {
            out.push(self.resolve_variant(variant_id)?);
        }
        Ok(out)
    }

    fn resolve_variant(&mut self, id: Id) -> Result<WireVariant, Error> {
        let item = self.item(id)?.clone();
        let ItemEnum::Variant(variant) = &item.inner else {
            return Err(Error::UnexpectedShape(format!(
                "item {:?} is not a variant",
                id.0
            )));
        };
        let name = item.name.clone().unwrap_or_default();
        let mut fields = Vec::new();
        let mut payload_type = None;
        match &variant.kind {
            VariantKind::Plain => {}
            VariantKind::Tuple(field_ids) => {
                // A tuple variant carries at most one payload element. Peel
                // `Box` (resolve_path already did) and branch on what is left:
                // a struct becomes the variant's field list (what a tagged
                // enum unions over), anything else is recorded as the payload
                // type (what an untagged enum's `oneOf` maps over).
                let Some(&field_id) = field_ids.iter().flatten().next() else {
                    return Err(Error::UnexpectedShape(format!(
                        "variant `{name}` has an empty tuple payload"
                    )));
                };
                let ty = self.resolve_field_type(field_id)?;
                match peel_struct(&ty) {
                    Some(inner_id) => {
                        self.resolve_struct(inner_id)?;
                        if let Some(s) = self.model.struct_at(inner_id) {
                            fields = s.fields.clone();
                        }
                    }
                    None => payload_type = Some(ty),
                }
            }
            VariantKind::Struct {
                fields: field_ids, ..
            } => {
                // Struct-like variants are not used by the wire format, but
                // resolve their fields for completeness.
                for &field_id in field_ids {
                    fields.push(self.resolve_field(field_id)?);
                }
            }
        }
        Ok(WireVariant {
            name: name.clone(),
            // Placeholder; `resolve_enum` overwrites it with the renamed label.
            label: name,
            fields,
            payload_type,
        })
    }

    fn resolve_field(&mut self, id: Id) -> Result<WireField, Error> {
        let item = self.item(id)?.clone();
        let ItemEnum::StructField(ty) = &item.inner else {
            return Err(Error::UnexpectedShape(format!(
                "item {:?} is not a struct field",
                id.0
            )));
        };
        let ty = self.resolve_type(ty)?;
        let attrs = SerdeAttrs::from_attrs(&item.attrs)?;
        let name = item.name.clone().unwrap_or_default();
        let wire_name = attrs.rename.clone().unwrap_or_else(|| name.clone());
        let required = !ty.is_option() && !attrs.default && attrs.default_fn.is_none();
        Ok(WireField {
            wire_name,
            ty,
            docs: sanitize_docs(item.docs.as_deref()),
            required,
            attrs,
        })
    }

    /// Resolve a struct field item's type directly (used for variant payloads,
    /// where the field is an anonymous tuple element).
    fn resolve_field_type(&mut self, field_id: Id) -> Result<WireType, Error> {
        let item = self.item(field_id)?;
        let ItemEnum::StructField(ty) = &item.inner else {
            return Err(Error::UnexpectedShape(format!(
                "item {:?} is not a struct field",
                field_id.0
            )));
        };
        self.resolve_type(ty)
    }

    fn resolve_type(&mut self, ty: &Type) -> Result<WireType, Error> {
        match ty {
            Type::Primitive(name) => Ok(WireType::Primitive(name.clone())),
            Type::ResolvedPath(path) => self.resolve_path(path),
            other => Err(Error::UnmappedType(describe_type(other))),
        }
    }

    fn resolve_path(&mut self, path: &Path) -> Result<WireType, Error> {
        let last = path.path.rsplit("::").next().unwrap_or(path.path.as_str());
        let args = path.args.as_deref();

        // Generic containers and the hand-written `Toggle`.
        match last {
            "Option" => {
                let inner = self.resolve_generic_arg(args, 0, "Option")?;
                return Ok(WireType::Option(Box::new(inner)));
            }
            "Vec" => {
                let inner = self.resolve_generic_arg(args, 0, "Vec")?;
                return Ok(WireType::Vec(Box::new(inner)));
            }
            "BTreeMap" => {
                let key = self.resolve_generic_arg(args, 0, "BTreeMap")?;
                let value = self.resolve_generic_arg(args, 1, "BTreeMap")?;
                return Ok(WireType::Map {
                    key: Box::new(key),
                    value: Box::new(value),
                });
            }
            "Box" => {
                // Peel the box: variant payloads box their struct.
                return self.resolve_generic_arg(args, 0, "Box");
            }
            "Toggle" => {
                // `Toggle<T>` is special-cased by name: its hand-written
                // `Deserialize` carries no serde attrs. Resolve `T` and record
                // it as the settings struct.
                let inner = self.resolve_generic_arg(args, 0, "Toggle")?;
                let settings = peel_struct(&inner).ok_or_else(|| {
                    Error::UnexpectedShape("Toggle<T>'s T is not a struct".to_string())
                })?;
                self.resolve_struct(settings)?;
                return Ok(WireType::Toggle(settings));
            }
            _ => {}
        }

        // Leaf types that are not primitives.
        match last {
            "String" | "SmolStr" => return Ok(WireType::Str),
            "PathBuf" => return Ok(WireType::PathBuf),
            _ => {}
        }
        if path.path == "toml::Value" {
            return Ok(WireType::TomlValue);
        }

        // A local struct or enum: resolve it and reference it by id. Anything
        // else — an external type, or one rustdoc did not index — is unmapped.
        if let Some(item) = self
            .krate
            .index
            .get(&path.id)
            .filter(|item| item.crate_id == self.local_crate)
        {
            match &item.inner {
                ItemEnum::Struct(_) => {
                    let id = path.id;
                    self.resolve_struct(id)?;
                    return Ok(WireType::Struct(id));
                }
                ItemEnum::Enum(_) => {
                    let id = path.id;
                    self.resolve_enum(id)?;
                    return Ok(WireType::Enum(id));
                }
                _ => {}
            }
        }
        Err(Error::UnmappedType(path.path.clone()))
    }

    fn resolve_generic_arg(
        &mut self,
        args: Option<&GenericArgs>,
        index: usize,
        context: &str,
    ) -> Result<WireType, Error> {
        let Some(GenericArgs::AngleBracketed { args, .. }) = args else {
            return Err(Error::UnexpectedShape(format!(
                "`{context}` is missing its generic arguments"
            )));
        };
        let Some(GenericArg::Type(inner)) = args.get(index) else {
            return Err(Error::UnexpectedShape(format!(
                "`{context}` generic argument {index} is not a type"
            )));
        };
        self.resolve_type(inner)
    }
}

/// Peel a `Struct(id)` reference out of a type, for variant payloads and
/// `Toggle<T>`.
fn peel_struct(ty: &WireType) -> Option<Id> {
    match ty {
        WireType::Struct(id) => Some(*id),
        _ => None,
    }
}

/// Apply serde's `rename_all` casing to a variant name. The wire format only
/// uses `kebab-case`; other casings fall through to the Rust name (no variant
/// in the config surface relies on one).
fn apply_rename_all(name: &str, rename_all: Option<&str>) -> String {
    match rename_all {
        Some("kebab-case") => kebab_case(name),
        _ => name.to_string(),
    }
}

/// `LlamaCpp` → `llama-cpp`: split on the camel-case boundaries, join with `-`.
fn kebab_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 2);
    for (i, ch) in name.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            out.push('-');
        }
        out.extend(ch.to_lowercase());
    }
    out
}

/// Rewrite rustdoc intra-doc links of the form `` [`X`] `` into plain code
/// spans `` `X` ``. The wire-format doc comments reference types this way
/// (e.g. `` [`RawAutoRestart`] ``), and neither emitter wants a link.
fn sanitize_docs(docs: Option<&str>) -> String {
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

/// A short human-readable description of an unmapped `Type`, for the
/// fail-closed error message.
fn describe_type(ty: &Type) -> String {
    match ty {
        Type::ResolvedPath(path) => path.path.clone(),
        Type::Generic(name) => name.clone(),
        Type::Primitive(name) => name.clone(),
        Type::DynTrait(_) => "dyn trait".to_string(),
        Type::ImplTrait(_) => "impl trait".to_string(),
        Type::FunctionPointer(_) => "fn pointer".to_string(),
        Type::Tuple(_) => "tuple".to_string(),
        Type::Slice(_) => "slice".to_string(),
        Type::Array { .. } => "array".to_string(),
        Type::Pat { .. } => "pattern type".to_string(),
        Type::Infer => "inferred type".to_string(),
        Type::RawPointer { .. } => "raw pointer".to_string(),
        Type::BorrowedRef { .. } => "borrowed reference".to_string(),
        _ => "unknown type".to_string(),
    }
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

    #[test]
    fn kebab_case_splits_camel_boundaries() {
        assert_eq!(kebab_case("LlamaCpp"), "llama-cpp");
        assert_eq!(kebab_case("IkLlama"), "ik-llama");
        assert_eq!(kebab_case("Command"), "command");
    }
}
