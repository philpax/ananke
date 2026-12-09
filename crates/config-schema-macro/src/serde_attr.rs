//! The strict serde-attr subset the derive consumes.
//!
//! Serde stays authoritative for parsing: the derive only reads these attrs
//! and never rewrites them. Any form outside the subset — an unknown key, a
//! non-flag use of a flag key, a non-string value, a path-shaped value — is a
//! compile error, preserving the old generator's fail-closed behavior at
//! compile time instead of at generation time.

use syn::{Error, Expr, Lit, Meta, Result};

/// The serde surface of one item (struct, field, or enum).
#[derive(Debug, Default)]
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

impl SerdeAttrs {
    /// Collect every `#[serde(...)]` attribute on an item.
    pub fn from_attrs(attrs: &[syn::Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for attr in attrs {
            if !attr.path().is_ident("serde") {
                continue;
            }
            let items = attr.parse_args_with(
                syn::punctuated::Punctuated::<Meta, syn::Token![,]>::parse_terminated,
            )?;
            for item in items {
                out.apply(&item)?;
            }
        }
        Ok(out)
    }

    fn apply(&mut self, item: &Meta) -> Result<()> {
        match item {
            Meta::Path(path) => {
                let key = path.get_ident().map(|i| i.to_string()).unwrap_or_default();
                match key.as_str() {
                    "deny_unknown_fields" => self.deny_unknown_fields = true,
                    "default" => self.default = true,
                    "flatten" => self.flatten = true,
                    "untagged" => self.untagged = true,
                    other => {
                        return Err(Error::new_spanned(
                            item,
                            format!(
                                "unsupported serde attribute `{other}`: the generator understands \
                                 deny_unknown_fields, default, flatten, and untagged as flags"
                            ),
                        ));
                    }
                }
                Ok(())
            }
            Meta::NameValue(nv) => {
                let key = nv
                    .path
                    .get_ident()
                    .map(|i| i.to_string())
                    .unwrap_or_default();
                let value = string_value(&nv.value, item)?;
                match key.as_str() {
                    "default" => self.default_fn = Some(value),
                    "alias" => self.aliases.push(value),
                    "rename" => self.rename = Some(value),
                    "tag" => self.tag = Some(value),
                    "rename_all" => self.rename_all = Some(value),
                    other => {
                        return Err(Error::new_spanned(
                            item,
                            format!(
                                "unsupported serde key `{other}`: the generator understands \
                                 default, alias, rename, tag, and rename_all as `key = \"value\"` items"
                            ),
                        ));
                    }
                }
                Ok(())
            }
            Meta::List(list) => Err(Error::new_spanned(
                item,
                format!(
                    "unsupported serde attribute `{}`: nested serde attributes are not understood",
                    list.path
                        .get_ident()
                        .map(|i| i.to_string())
                        .unwrap_or_default()
                ),
            )),
        }
    }
}

/// The string of a `key = "<literal>"` value; anything else is an error.
fn string_value(expr: &Expr, span: &impl quote::ToTokens) -> Result<String> {
    match expr {
        Expr::Lit(syn::ExprLit {
            lit: Lit::Str(lit), ..
        }) => Ok(lit.value()),
        other => Err(Error::new_spanned(
            other,
            format!(
                "unsupported serde value in `{}`: values must be string literals",
                quote::ToTokens::to_token_stream(span)
            ),
        )),
    }
}
