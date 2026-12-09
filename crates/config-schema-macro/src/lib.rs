//! The `#[derive(ConfigSchema)]` proc macro.
//!
//! Reads the target type's serde attributes, `#[config_schema(...)]`
//! metadata, doc comments, and field types, and emits (1) always-compiled
//! typed default consts and (2) feature-gated spec consts for docgen. See
//! the `ananke-config-schema` crate docs for the contract.

use proc_macro::TokenStream;
use syn::{DeriveInput, Result};

mod schema_attr;
mod serde_attr;
mod ty_map;

/// Derive `ConfigSchema` for a parse struct or enum.
///
/// The derive is fail-closed: an unmappable field type, an unknown
/// `#[config_schema]` key, an unrecognized serde attr form, a shape-mismatched
/// `effective_default`, or `toggle` on a non-`Toggle` field is a compile
/// error naming the offending type, field, or key.
#[proc_macro_derive(ConfigSchema, attributes(config_schema, serde))]
pub fn derive_config_schema(input: TokenStream) -> TokenStream {
    let input = syn::parse_macro_input!(input as DeriveInput);
    match expand(&input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand(input: &DeriveInput) -> Result<proc_macro2::TokenStream> {
    let mut out = proc_macro2::TokenStream::new();
    out.extend(ty_map::expand_struct_or_enum(input)?);
    Ok(out)
}

/// Join doc-comment lines the way rustdoc does: syn hands each `///` line as
/// a `#[doc = " ..."]` value with one leading space; strip exactly one
/// leading space per line (a bare `///` becomes an empty line) and join with
/// newlines. The walker then sanitizes intra-doc links, exactly as the
/// rustdoc pipeline did.
pub(crate) fn docs_of(attrs: &[syn::Attribute]) -> String {
    let mut lines: Vec<String> = Vec::new();
    for attr in attrs {
        if !attr.path().is_ident("doc") {
            continue;
        }
        let syn::Meta::NameValue(nv) = &attr.meta else {
            continue;
        };
        let syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(lit),
            ..
        }) = &nv.value
        else {
            continue;
        };
        let value = lit.value();
        lines.push(value.strip_prefix(' ').unwrap_or(&value).to_string());
    }
    lines.join("\n")
}
