//! A description of the config file format, derived from the types that parse it.
//!
//! `#[derive(ConfigSchema)]` reads a parse type's serde attributes, doc
//! comments, and `#[config_schema(...)]` metadata into a [`ConfigType`].
//! `cargo xtask gen-config` renders the configuration reference and the Nix option
//! tree from `<RawConfig as ConfigSchema>::TYPE`. Serde stays authoritative for
//! parsing; the derive only reads its attributes, and rejects any it does not
//! understand rather than describing the format wrongly.
//!
//! The `#[config_schema(...)]` keys on a field are:
//!
//! - `default = <expr>`: the value applied when the field is unset. The derive
//!   also emits it as a `DEFAULT_<FIELD>` associated const, which is what the
//!   code applying the default reads. The documented and applied values are
//!   therefore one declaration.
//! - `doc_default = "<cell>"`: the Default cell, verbatim, where the value alone
//!   does not describe it.
//! - `inherits_defaults`: an unset field falls back to `[defaults]` first.
//! - `duration`: the field is a duration string, and its `default` is in
//!   milliseconds.

use std::{collections::BTreeMap, convert::Infallible, path::PathBuf};

pub use ananke_config_schema_macro::ConfigSchema;
use smol_str::SmolStr;

/// A type that appears in the config file.
pub trait ConfigSchema {
    /// The const form of a default for a field of this type: `&'static str` for
    /// strings, since a `String` cannot be const. `Infallible` where a field
    /// cannot declare one.
    type Default: ToString;
    /// The type's shape in the config file.
    const TYPE: ConfigType;
}

/// The shape of a value in the config file.
#[derive(Debug, Clone, Copy)]
pub enum ConfigType {
    /// A bool, integer, or float, by its Rust name.
    Primitive(&'static str),
    /// A string.
    String,
    /// A string naming a path.
    Path,
    /// An arbitrary TOML value.
    Value,
    /// A value that may be absent.
    Option(&'static ConfigType),
    /// An array.
    List(&'static ConfigType),
    /// A table with arbitrary keys.
    Map(&'static ConfigType),
    /// A bool, or a settings table that also enables.
    Toggle(&'static ConfigType),
    /// A table with known keys.
    Struct(&'static ConfigStruct),
    /// A table whose `tag` key selects a variant.
    Tagged(&'static ConfigTagged),
    /// A value of any one of several types.
    Untagged(&'static [ConfigType]),
    /// A string from a fixed vocabulary, and the one an unset field means.
    Choice {
        /// The accepted spellings.
        labels: &'static [&'static str],
        /// The spelling of the `#[default]` variant.
        default: Option<&'static str>,
    },
}

impl ConfigType {
    /// The type without its outer `Option`, if it has one.
    pub fn non_optional(self) -> Self {
        match self {
            Self::Option(inner) => *inner,
            other => other,
        }
    }

    /// The fields of a struct type. Panics on anything else, which in the
    /// derive's const context is a compile error.
    pub const fn expect_struct(self) -> &'static ConfigStruct {
        match self {
            Self::Struct(spec) => spec,
            _ => panic!("a tagged enum's payload must be a struct"),
        }
    }
}

/// A table with known keys.
#[derive(Debug)]
pub struct ConfigStruct {
    /// The Rust name, which identifies the struct.
    pub name: &'static str,
    /// The fields, in declaration order.
    pub fields: &'static [ConfigField],
}

/// A table whose `tag` key selects a variant.
#[derive(Debug)]
pub struct ConfigTagged {
    /// The Rust name, which identifies the enum.
    pub name: &'static str,
    /// The discriminating key.
    pub tag: &'static str,
    /// Each variant's tag value and the keys it accepts.
    pub variants: &'static [(&'static str, &'static ConfigStruct)],
}

/// One key of a [`ConfigStruct`].
#[derive(Debug)]
pub struct ConfigField {
    /// The TOML key.
    pub name: &'static str,
    /// Other spellings the parser accepts.
    pub aliases: &'static [&'static str],
    /// The value's type.
    pub ty: ConfigType,
    /// The field's doc comment.
    pub docs: &'static str,
    /// Serde fills the field in when the key is absent.
    pub serde_default: bool,
    /// The fields of `ty` are keys of the enclosing table.
    pub flatten: bool,
    /// The value is a duration string.
    pub duration: bool,
    /// An unset field falls back to `[defaults]` before `default`.
    pub inherits_defaults: bool,
    /// The value an unset field takes.
    pub default: ConfigDefault,
}

impl ConfigField {
    /// Whether the parser rejects a table without this key.
    pub fn is_required(&self) -> bool {
        !self.serde_default && !matches!(self.ty, ConfigType::Option(_))
    }
}

/// The value an unset field takes.
#[derive(Debug)]
pub enum ConfigDefault {
    /// Nothing is recorded; the type decides.
    None,
    /// A description, where no single value applies.
    Doc(&'static str),
    /// A value, rendered on demand because formatting is not const.
    Value(fn() -> String),
    /// A duration, in milliseconds.
    DurationMs(u64),
}

macro_rules! impl_schema {
    ($($ty:ty, $default:ty, $shape:expr;)*) => {
        $(impl ConfigSchema for $ty {
            type Default = $default;
            const TYPE: ConfigType = $shape;
        })*
    };
}

impl_schema! {
    bool, bool, ConfigType::Primitive("bool");
    u8, u8, ConfigType::Primitive("u8");
    u16, u16, ConfigType::Primitive("u16");
    u32, u32, ConfigType::Primitive("u32");
    u64, u64, ConfigType::Primitive("u64");
    usize, usize, ConfigType::Primitive("usize");
    i32, i32, ConfigType::Primitive("i32");
    f32, f32, ConfigType::Primitive("f32");
    f64, f64, ConfigType::Primitive("f64");
    String, &'static str, ConfigType::String;
    SmolStr, &'static str, ConfigType::String;
    PathBuf, &'static str, ConfigType::Path;
    toml::Value, Infallible, ConfigType::Value;
}

impl<T: ConfigSchema> ConfigSchema for Option<T> {
    type Default = T::Default;
    const TYPE: ConfigType = ConfigType::Option(&T::TYPE);
}

impl<T: ConfigSchema> ConfigSchema for Box<T> {
    type Default = T::Default;
    const TYPE: ConfigType = T::TYPE;
}

impl<T: ConfigSchema> ConfigSchema for Vec<T> {
    type Default = Infallible;
    const TYPE: ConfigType = ConfigType::List(&T::TYPE);
}

impl<T: ConfigSchema> ConfigSchema for BTreeMap<String, T> {
    type Default = Infallible;
    const TYPE: ConfigType = ConfigType::Map(&T::TYPE);
}
