//! The compile-time config-format schema: the spec data model the
//! `ConfigSchema` derive projects parse types into, plus the derive itself.
//!
//! The parse types in `ananke-config` are the single source of truth for the
//! config format. Their serde attributes stay authoritative for parsing; the
//! derive only *reads* them (plus the `#[config_schema(...)]` metadata, the
//! doc comments, and the field types) and projects them into `&'static` specs
//! that docgen (`xtask gen-config`) consumes to render the configuration
//! guide and the Nix option tree, and into always-compiled
//! `EFFECTIVE_DEFAULT_*` consts that the validate layer consumes for applied
//! defaults.
//!
//! The model is consumer-agnostic: it records generic schema facts, and
//! every rendering decision stays in the emitters. It mirrors the resolved
//! model the emitters consumed when the input was rustdoc JSON, so the
//! walker that turns specs into that model can be parity-checked against the
//! old pipeline.
//!
//! # The `#[config_schema(...)]` vocabulary
//!
//! Unknown keys are compile errors. The keys are:
//!
//! - `effective_default = <expr>` — an applied default value. The derive
//!   emits `pub(crate) const EFFECTIVE_DEFAULT_<STRUCT>_<FIELD> = <expr>;`
//!   next to the type (struct-qualified, because field names collide across
//!   modules), and the spec records `ConfigDefault::Value`. String-family
//!   fields take a string-literal expression; duration fields take a `u64`
//!   millisecond constant; other fields take a literal or a path. A shape
//!   mismatch is a derive compile error naming the field.
//! - `doc_default = "<cell>"` — a docs-only rendered Default cell, recorded
//!   as `ConfigDefault::Doc` and rendered verbatim. It has no validate-layer
//!   consumption.
//! - `inherits_defaults` — flag; rendering appends " (or `[defaults]`
//!   value)".
//! - `validate_required` — flag, or `validate_required = "<note>"` for a
//!   rendered note such as `"(command only)"`. Records
//!   `validate_required: Some(note)` on the field spec. The check itself stays
//!   imperative in the validate layer; this is the docs/check fact.
//! - `duration` — flag; the field is a duration string in the config file.
//!   It relaxes an `effective_default` to a `u64` millisecond reference and
//!   renders the Type column as "duration string".
//! - `toggle` — marks a field whose type is `Toggle<T>` (or
//!   `Option<Toggle<T>>`), so the derive records
//!   `ConfigType::Toggle { payload }` against the concrete settings struct's
//!   spec. Recognition is by this explicit attribute, never by heuristics:
//!   `toggle` on a non-`Toggle` field, or a `Toggle<T>` field without the
//!   attribute, is a compile error.
//!
//! # What the derive consumes and emits
//!
//! Consumed: `#[serde(...)]` attrs (strict subset — `deny_unknown_fields`,
//! `default`, `default = "<fn>"`, `alias`, `rename`, `flatten`, `tag`,
//! `rename_all`, `untagged`; any other form is a compile error), the
//! `#[config_schema(...)]` vocabulary above, doc comments, and field types
//! (a closed vocabulary: primitives, `String`, `SmolStr`, `PathBuf`,
//! `toml::Value`, `Vec<T>`, `BTreeMap<K, V>`, `Option<T>`, `Box<T>` peeled,
//! and references to other deriving types; anything else is a compile error
//! naming the type).
//!
//! Emitted, unconditionally: one `EFFECTIVE_DEFAULT_<STRUCT>_<FIELD>` const
//! per `effective_default` field.
//!
//! Emitted under `#[cfg(feature = "config-schema")]` on the host crate (the
//! derive writes the gate itself): one `pub const SCHEMA_<TYPE>` per type, a
//! `serde_default_<struct>_<field>` wrapper fn per serde-fn-defaulted field
//! (referenced by the spec as a fn pointer), and the `ConfigSchema` impl for
//! the type, which is a zero-sized marker `SCHEMA` associated const pointing
//! at the standalone const. Standalone consts rather than only associated
//! consts because cross-crate references to another crate's `SCHEMA` do not
//! promote into a `'static` context; each parse module re-exports its
//! `SCHEMA_*` consts so sibling modules (and the per-module `SCHEMA_TYPES`
//! registries) name them directly.
//!
//! Serde stays authoritative for parsing: the derive reads the serde attrs
//! and never rewrites them, so there is no parsing behavior change.

pub use ananke_config_schema_macro::ConfigSchema;

/// A struct's full spec: its name, its doc comment, and its fields.
#[derive(Debug, PartialEq)]
pub struct ConfigStructSpec {
    pub name: &'static str,
    /// The raw doc comment (walker sanitizes).
    pub docs: &'static str,
    pub fields: &'static [ConfigFieldSpec],
}

/// One field's spec.
#[derive(Debug, PartialEq)]
pub struct ConfigFieldSpec {
    /// The canonical TOML key (serde `rename` applied).
    pub schema_name: &'static str,
    pub aliases: &'static [&'static str],
    pub ty: &'static ConfigType,
    /// Schema-level requiredness: not an `Option` and no serde default.
    pub required: bool,
    pub default: ConfigDefault,
    /// The raw doc comment (walker sanitizes).
    pub docs: &'static str,
    /// `#[serde(flatten)]`: docs skip the row; nix inlines the options.
    /// A bare `#[serde(default)]` (independent of `default`): a non-`Option`
    /// field carrying it is still optional for rendering purposes.
    pub serde_default: bool,
    /// A `#[serde(default = "<fn>")]` (independent of `default`).
    pub serde_default_fn: bool,
    pub flatten: bool,
    /// `#[config_schema(duration)]`: a duration-string field.
    pub duration: bool,
    /// `None`, or `Some(note)` where `note` is the rendered fragment after
    /// `*required*` (the empty string for a plain `*required*`).
    pub validate_required: Option<&'static str>,
    pub inherits_defaults: bool,
}

/// A field's type, in the closed vocabulary the derive maps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfigType {
    Primitive(&'static str),
    Str,
    PathBuf,
    TomlValue,
    Option(&'static ConfigType),
    List(&'static ConfigType),
    Map {
        key: &'static ConfigType,
        value: &'static ConfigType,
    },
    Struct(&'static ConfigStructSpec),
    Enum(&'static ConfigEnumSpec),
    /// `Toggle<T>`: a bare bool or a settings table. `payload` is the
    /// settings struct's spec.
    Toggle {
        payload: &'static ConfigStructSpec,
    },
}

impl ConfigType {
    /// True when the type is (or wraps) an `Option`, i.e. the field may be
    /// absent. Only the top level counts.
    pub fn is_option(&self) -> bool {
        matches!(self, ConfigType::Option(_))
    }
}

/// An enum's full spec.
#[derive(Debug, PartialEq)]
pub struct ConfigEnumSpec {
    pub name: &'static str,
    /// The raw doc comment (walker sanitizes).
    pub docs: &'static str,
    pub kind: ConfigEnumKind,
}

/// Tagged (discriminated by `tag`), untagged, or plain (variant names
/// after `rename_all`, with no payload).
#[derive(Debug, PartialEq)]
pub enum ConfigEnumKind {
    Tagged {
        tag: &'static str,
        variants: &'static [ConfigVariant],
    },
    Untagged {
        variants: &'static [ConfigVariant],
    },
    /// A payload-free enum spelled as a bare string (`"layer"`): every
    /// variant is a unit variant and the label is the wire spelling.
    Plain {
        variants: &'static [ConfigVariant],
    },
}

/// One enum variant.
#[derive(Debug, PartialEq)]
pub struct ConfigVariant {
    /// The variant's Rust name.
    pub name: &'static str,
    /// The serde tag label (`rename_all` applied; tagged enums only — the
    /// Rust name otherwise).
    pub label: &'static str,
    /// True when this variant carries `#[default]` (plain enums only).
    pub is_default: bool,
    /// The struct payload's spec; `Box<T>` is peeled. `None` for unit and
    /// scalar-payload variants.
    pub payload: Option<&'static ConfigStructSpec>,
    /// A non-struct payload's type (an untagged enum's `u32` / `SmolStr`).
    pub payload_type: Option<&'static ConfigType>,
}

/// Where a field's Default cell comes from.
#[derive(Debug)]
pub enum ConfigDefault {
    /// No recorded default; renders "unset (daemon default)".
    None,
    /// A bare `#[serde(default)]`.
    SerdeBare,
    /// A docs-only rendered cell (`#[config_schema(doc_default = "...")]`).
    Doc(&'static str),
    /// A typed default, rustc-evaluated (an `effective_default`).
    Value(ConfigValue),
    /// A serde `default = "<fn>"` site: a wrapper fn pointer the derive
    /// emits; docgen calls it at runtime and renders the cell backticked.
    SerdeFn(fn() -> String),
}

impl PartialEq for ConfigDefault {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::None, Self::None) => true,
            (Self::SerdeBare, Self::SerdeBare) => true,
            (Self::Doc(a), Self::Doc(b)) => a == b,
            (Self::Value(a), Self::Value(b)) => a == b,
            (Self::SerdeFn(a), Self::SerdeFn(b)) => {
                (*a as fn() -> String) as usize == (*b as fn() -> String) as usize
            }
            _ => false,
        }
    }
}

/// A scalar typed default, as recorded in the spec. Duration defaults are
/// milliseconds (`DurationMs`); string-family defaults are the literal text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfigValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'static str),
    DurationMs(u64),
}

/// A reference to either spec kind, for the per-module registries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfigSpecRef {
    Struct(&'static ConfigStructSpec),
    Enum(&'static ConfigEnumSpec),
}

impl ConfigSpecRef {
    /// The item's Rust name.
    pub fn name(&self) -> &'static str {
        match self {
            ConfigSpecRef::Struct(s) => s.name,
            ConfigSpecRef::Enum(e) => e.name,
        }
    }
}

/// The marker trait every `#[derive(ConfigSchema)]` type implements.
///
/// `SCHEMA` is `&'static` so a containing type's derive can name the nested
/// type's spec in its own `'static` spec. It points at the standalone
/// `SCHEMA_<TYPE>` const the derive also emits, which is what cross-crate
/// consumers (docgen) and sibling modules reference.
pub trait ConfigSchema {
    /// The type's spec, as a reference to a `ConfigSpecRef`.
    const SCHEMA: &'static ConfigSpecRef;
}

/// The `ConfigType` for a nested deriving type, resolved from its `SCHEMA`.
///
/// The derive emits `&spec_type::<T>()` for every nested struct/enum field
/// type; the `const fn` call promotes into the containing type's `'static`
/// spec. The match copies the `&'static` spec pointer rather than
/// referencing a temporary, which is what makes the promotion work.
pub const fn spec_type<T: ConfigSchema>() -> ConfigType {
    match T::SCHEMA {
        ConfigSpecRef::Struct(s) => ConfigType::Struct(s),
        ConfigSpecRef::Enum(e) => ConfigType::Enum(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_ref_names() {
        static SPEC: ConfigStructSpec = ConfigStructSpec {
            name: "Foo",
            docs: "",
            fields: &[],
        };
        assert_eq!(ConfigSpecRef::Struct(&SPEC).name(), "Foo");
    }

    #[test]
    fn option_detection_is_top_level_only() {
        static INNER: ConfigType = ConfigType::Primitive("u32");
        static OPT: ConfigType = ConfigType::Option(&INNER);
        assert!(OPT.is_option());
        assert!(!INNER.is_option());
    }
}
