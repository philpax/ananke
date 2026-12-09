//! The `#[config_schema(...)]` vocabulary (see the `ananke-config-schema`
//! crate docs). Unknown keys and malformed values are compile errors.

use proc_macro2::TokenStream;
use quote::ToTokens as _;
use syn::{Error, Expr, Lit, Meta, Result};

/// The `#[config_schema(...)]` metadata of one field.
#[derive(Debug, Default)]
pub struct SchemaAttrs {
    /// `effective_default = <expr>`: the token stream to emit as the
    /// `EFFECTIVE_DEFAULT_*` const body.
    pub effective_default: Option<TokenStream>,
    /// `doc_default = "<cell>"`: a docs-only rendered cell.
    pub doc_default: Option<String>,
    pub inherits_defaults: bool,
    /// `validate_required` (the note is the empty string) or
    /// `validate_required = "<note>"`.
    pub validate_required: Option<String>,
    pub duration: bool,
    pub toggle: bool,
    pub quoted_string: bool,
}

impl SchemaAttrs {
    /// Collect every `#[config_schema(...)]` attribute on a field. An unknown
    /// key is a compile error naming the key.
    pub fn from_attrs(attrs: &[syn::Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for attr in attrs {
            if !attr.path().is_ident("config_schema") {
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
                    "inherits_defaults" => self.inherits_defaults = true,
                    "duration" => self.duration = true,
                    "quoted_string" => self.quoted_string = true,
                    "toggle" => self.toggle = true,
                    "validate_required" => {
                        self.validate_required = Some(String::new());
                    }
                    other => {
                        return Err(Error::new_spanned(
                            item,
                            format!(
                                "unknown config_schema key `{other}`: the vocabulary is \
                                 effective_default, doc_default, inherits_defaults, \
                                 validate_required, duration, and toggle"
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
                match key.as_str() {
                    "effective_default" => {
                        self.effective_default = Some(nv.value.to_token_stream());
                    }
                    "doc_default" => {
                        self.doc_default = Some(string_value(&nv.value, item)?);
                    }
                    "validate_required" => {
                        self.validate_required = Some(string_value(&nv.value, item)?);
                    }
                    other => {
                        return Err(Error::new_spanned(
                            item,
                            format!(
                                "unknown config_schema key `{other}`: the vocabulary is \
                                 effective_default, doc_default, inherits_defaults, \
                                 validate_required, duration, and toggle"
                            ),
                        ));
                    }
                }
                Ok(())
            }
            Meta::List(list) => Err(Error::new_spanned(
                item,
                format!(
                    "unknown config_schema item `{}`: nested config_schema attributes are not understood",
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
                "unsupported config_schema value in `{}`: values must be string literals",
                span.to_token_stream()
            ),
        )),
    }
}
