//! Parse the `#[serde(...)]` attribute strings rustdoc records on wire types.
//!
//! rustdoc hands every attribute over as a plain source-form string
//! (`Attribute::Other`), so the serde surface the generator depends on has to
//! be read out of text: `#[serde(default = "default_management_listen")]`,
//! `#[serde(alias = "vram_gb")]`, `#[serde(tag = "template", rename_all =
//! "kebab-case")]`, and so on. The parser is deliberately small — it only
//! understands the handful of serde keys the config wire format actually
//! uses, and rejects anything else rather than guessing.

use rustdoc_types::Attribute;

/// The serde surface of one wire item (struct, field, or enum variant).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SerdeAttrs {
    /// `#[serde(deny_unknown_fields)]` — unknown keys are a parse error.
    pub deny_unknown_fields: bool,
    /// `#[serde(default)]` — the field falls back to `Default::default()`.
    pub default: bool,
    /// `#[serde(default = "<fn>")]` — the field falls back to `<fn>()`.
    pub default_fn: Option<String>,
    /// `#[serde(alias = "<x>")]`, possibly several — alternative TOML keys.
    pub aliases: Vec<String>,
    /// `#[serde(rename = "<x>")]` — the canonical TOML key.
    pub rename: Option<String>,
    /// `#[serde(flatten)]` — the nested struct's fields merge into this one.
    pub flatten: bool,
    /// `#[serde(tag = "<x>")]` — the enum discriminator key.
    pub tag: Option<String>,
    /// `#[serde(rename_all = "<case>")]` — variant label casing.
    pub rename_all: Option<String>,
    /// `#[serde(untagged)]` — the enum has no discriminator.
    pub untagged: bool,
}

impl SerdeAttrs {
    /// Collect the serde attributes from `attrs`, ignoring every non-serde
    /// attribute. A malformed serde attribute is an error: the wire format's
    /// contract is exactly this key set, so an unexpected shape means the
    /// parser's understanding has drifted from the source.
    pub fn from_attrs(attrs: &[Attribute]) -> Result<Self, Error> {
        let mut out = Self::default();
        for attr in attrs {
            let Attribute::Other(text) = attr else {
                continue;
            };
            let Some(inner) = serde_payload(text) else {
                continue;
            };
            for item in split_items(inner)? {
                out.apply(&item)?;
            }
        }
        Ok(out)
    }

    fn apply(&mut self, item: &str) -> Result<(), Error> {
        let item = item.trim();
        if item.is_empty() {
            return Ok(());
        }
        if let Some((key, value)) = item.split_once('=') {
            let key = key.trim();
            let value = unquote(value.trim())?;
            match key {
                "default" => self.default_fn = Some(value),
                "alias" => self.aliases.push(value),
                "rename" => self.rename = Some(value),
                "tag" => self.tag = Some(value),
                "rename_all" => self.rename_all = Some(value),
                other => {
                    return Err(Error::Unsupported(format!(
                        "serde key `{other}` in `{item}` is not one the generator understands"
                    )));
                }
            }
            return Ok(());
        }
        match item {
            "deny_unknown_fields" => self.deny_unknown_fields = true,
            "default" => self.default = true,
            "flatten" => self.flatten = true,
            "untagged" => self.untagged = true,
            other => {
                return Err(Error::Unsupported(format!(
                    "serde item `{other}` is not one the generator understands"
                )));
            }
        }
        Ok(())
    }
}

/// Extract the comma-separated payload of a `#[serde(...)]` attribute, or
/// `None` when `text` is not a serde attribute at all.
fn serde_payload(text: &str) -> Option<&str> {
    let text = text.trim();
    let rest = text.strip_prefix("#[serde(")?;
    let rest = rest.strip_suffix(")]")?;
    Some(rest)
}

/// Split the serde payload on top-level commas. Values are quoted strings, so
/// a comma inside quotes does not separate items; nothing else in the payload
/// nests.
fn split_items(payload: &str) -> Result<Vec<String>, Error> {
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut escaped = false;
    for ch in payload.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => {
                current.push(ch);
                escaped = true;
            }
            '"' => {
                in_quotes = !in_quotes;
                current.push(ch);
            }
            ',' if !in_quotes => {
                items.push(std::mem::take(&mut current));
            }
            _ => current.push(ch),
        }
    }
    if in_quotes {
        return Err(Error::Unsupported(
            "unbalanced quote in a serde attribute".to_string(),
        ));
    }
    items.push(current);
    Ok(items)
}

/// Strip the surrounding double quotes from a serde attribute value.
fn unquote(value: &str) -> Result<String, Error> {
    if value.len() >= 2 && value.starts_with('"') && value.ends_with('"') {
        Ok(value[1..value.len() - 1].to_string())
    } else {
        Err(Error::Unsupported(format!(
            "serde attribute value `{value}` is not a quoted string"
        )))
    }
}

#[derive(Debug)]
pub enum Error {
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "unsupported serde attribute: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    fn attrs(text: &str) -> SerdeAttrs {
        SerdeAttrs::from_attrs(&[Attribute::Other(text.to_string())]).unwrap()
    }

    #[test]
    fn parses_bare_flags() {
        let a = attrs("#[serde(deny_unknown_fields)]");
        assert!(a.deny_unknown_fields);
        let a = attrs("#[serde(flatten)]");
        assert!(a.flatten);
        let a = attrs("#[serde(untagged)]");
        assert!(a.untagged);
    }

    #[test]
    fn parses_default_variants() {
        let a = attrs("#[serde(default)]");
        assert!(a.default);
        assert_eq!(a.default_fn, None);

        let a = attrs("#[serde(default = \"default_management_listen\")]");
        assert!(!a.default);
        assert_eq!(a.default_fn.as_deref(), Some("default_management_listen"));
    }

    #[test]
    fn parses_multiple_items_in_one_attribute() {
        let a = attrs("#[serde(default, rename = \"service\")]");
        assert!(a.default);
        assert_eq!(a.rename.as_deref(), Some("service"));
    }

    #[test]
    fn parses_tag_and_rename_all() {
        let a = attrs("#[serde(tag = \"template\", rename_all = \"kebab-case\")]");
        assert_eq!(a.tag.as_deref(), Some("template"));
        assert_eq!(a.rename_all.as_deref(), Some("kebab-case"));
    }

    #[test]
    fn parses_alias() {
        let a = attrs("#[serde(alias = \"vram_gb\")]");
        assert_eq!(a.aliases, ["vram_gb"]);
    }

    #[test]
    fn ignores_non_serde_attributes() {
        let a = SerdeAttrs::from_attrs(&[
            Attribute::Other("#[derive(Debug)]".to_string()),
            Attribute::NonExhaustive,
            Attribute::Other("#[serde(default)]".to_string()),
        ])
        .unwrap();
        assert!(a.default);
    }

    #[test]
    fn rejects_unknown_serde_key() {
        let err =
            SerdeAttrs::from_attrs(&[Attribute::Other("#[serde(skip)]".to_string())]).unwrap_err();
        assert!(format!("{err}").contains("skip"));
    }

    #[test]
    fn comma_inside_quotes_does_not_split() {
        // A rename containing a comma stays one item. (Nothing in the current
        // wire format does this; the guard keeps the splitter honest.)
        let a = attrs("#[serde(rename = \"a,b\", default)]");
        assert_eq!(a.rename.as_deref(), Some("a,b"));
        assert!(a.default);
    }
}
