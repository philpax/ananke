//! The internal wire model the two emitters consume.
//!
//! Produced by the spec walker (`spec_walk`) from the compile-time
//! `ConfigSchema` specs. The model is name-keyed: the parse types' names
//! are unique in the wire format, and the spec walker resolves references
//! by spec pointer, so no id space is needed.

use std::collections::BTreeMap;

/// The resolved wire format, keyed by type name.
#[derive(Debug)]
pub struct WireModel {
    /// The `RawConfig` root struct name.
    pub root: String,
    /// Every reachable struct, by name.
    pub structs_by_name: BTreeMap<String, WireStruct>,
    /// Every reachable enum, by name.
    pub enums_by_name: BTreeMap<String, WireEnum>,
}

impl WireModel {
    /// A struct by name, or `None`.
    pub fn struct_at(&self, name: &str) -> Option<&WireStruct> {
        self.structs_by_name.get(name)
    }

    /// An enum by name, or `None`.
    pub fn enum_at(&self, name: &str) -> Option<&WireEnum> {
        self.enums_by_name.get(name)
    }
}

/// A resolved struct: its fields plus the serde surface the spec recorded.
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
    /// A payload-free enum spelled as a bare string (`"layer"`), with an
    /// optional `#[default]` variant recorded as `default_label`.
    Plain {
        #[expect(
            dead_code,
            reason = "the variant labels are kept as a model fact; emitters render the default label and the string type"
        )]
        variants: Vec<WireVariant>,
        default_label: Option<String>,
    },
}

/// One enum variant and its payload fields.
#[derive(Debug)]
#[expect(
    dead_code,
    reason = "the Rust variant name is kept as a model fact; emitters render the label"
)]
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
#[expect(
    dead_code,
    reason = "validate_required and inherits_defaults are folded into default_cell by the walker; kept as model facts"
)]
pub struct WireField {
    /// The canonical TOML key: `rename` when present, else the field name.
    pub wire_name: String,
    pub ty: WireType,
    /// Sanitized doc comment.
    pub docs: String,
    /// The field's serde attributes, as recorded by the spec.
    pub attrs: SerdeAttrs,
    /// True when serde requires the key: not an `Option` and no `default`.
    pub required: bool,
    /// The rendered Default cell, when the spec decides one (validate-
    /// required, wire-required, serde-fn, typed, or doc default). `None`
    /// leaves the residual rules to the emitter.
    pub default_cell: Option<String>,
    /// `#[config_schema(duration)]`: renders "duration string" as the type.
    pub duration: bool,
    /// `#[config_schema(validate_required)]`: the rendered note, when any.
    pub validate_required: Option<String>,
    /// `#[config_schema(inherits_defaults)]`.
    pub inherits_defaults: bool,
}

/// The serde surface of one wire field, as recorded by the spec walker.
/// Only the facts the emitters' mechanical rules read are kept.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SerdeAttrs {
    pub deny_unknown_fields: bool,
    pub default: bool,
    pub default_fn: Option<String>,
    pub aliases: Vec<String>,
    pub rename: Option<String>,
    pub flatten: bool,
    pub tag: Option<String>,
    pub rename_all: Option<String>,
    pub untagged: bool,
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
    /// A nested struct, by name.
    Struct(String),
    /// A nested enum (tagged or untagged), by name.
    Enum(String),
    /// `Toggle<T>` — a bool-or-settings-table trigger; `T` is the settings
    /// struct, named. Special-cased by `#[config_schema(toggle)]` because
    /// its hand-written `Deserialize` carries no serde attributes.
    Toggle(String),
}

impl WireType {
    /// True when the type is (or wraps) an `Option`, i.e. the field may be
    /// absent. Only the top level counts: `Option<Vec<T>>` is optional, but a
    /// bare `Vec<T>` is required unless a serde default says otherwise.
    pub fn is_option(&self) -> bool {
        matches!(self, WireType::Option(_))
    }
}
