//! The `#[derive(ConfigSchema)]` proc macro. See the `ananke-config-schema`
//! crate for what it derives and the `#[config_schema(...)]` vocabulary.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    Attribute, Data, DeriveInput, Error, Expr, ExprPath, Field, Fields, LitStr, Result, Token,
    Variant, spanned::Spanned,
};

/// Derive `ConfigSchema` for a parse struct or enum.
#[proc_macro_derive(ConfigSchema, attributes(config_schema))]
pub fn derive_config_schema(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let input = syn::parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(Error::into_compile_error)
        .into()
}

fn expand(input: &DeriveInput) -> Result<TokenStream> {
    let name = &input.ident;
    let name_str = name.to_string();
    let serde = SerdeAttrs::parse(&input.attrs)?;
    let mut consts = TokenStream::new();
    let (default_type, shape) = match &input.data {
        Data::Struct(data) => {
            let mut fields = Vec::new();
            for field in &data.fields {
                let (spec, default) = expand_field(field, &serde)?;
                fields.push(spec);
                consts.extend(default);
            }
            (
                quote! { ::std::convert::Infallible },
                quote! { Struct(&::ananke_config_schema::ConfigStruct {
                    name: #name_str,
                    fields: &[#(#fields),*],
                }) },
            )
        }
        Data::Enum(data) if serde.untagged => {
            let payloads = data
                .variants
                .iter()
                .map(|variant| {
                    payload(variant)?.ok_or_else(|| {
                        Error::new(variant.span(), "an untagged variant needs a payload")
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            (
                quote! { &'static str },
                quote! { Untagged(&[
                    #(<#payloads as ::ananke_config_schema::ConfigSchema>::TYPE),*
                ]) },
            )
        }
        Data::Enum(data) if let Some(tag) = &serde.tag => {
            let mut variants = Vec::new();
            for variant in &data.variants {
                let label = serde.label(variant)?;
                let fields = match payload(variant)? {
                    Some(ty) => quote! {
                        <#ty as ::ananke_config_schema::ConfigSchema>::TYPE.expect_struct()
                    },
                    None => quote! {
                        &::ananke_config_schema::ConfigStruct { name: "", fields: &[] }
                    },
                };
                variants.push(quote! { (#label, #fields) });
            }
            (
                quote! { ::std::convert::Infallible },
                quote! { Tagged(&::ananke_config_schema::ConfigTagged {
                    name: #name_str,
                    tag: #tag,
                    variants: &[#(#variants),*],
                }) },
            )
        }
        Data::Enum(data) => {
            let mut labels = Vec::new();
            let mut default = quote! { ::std::option::Option::None };
            for variant in &data.variants {
                if payload(variant)?.is_some() {
                    return Err(Error::new(
                        variant.span(),
                        "an enum with payloads must be #[serde(tag = \"...\")] or #[serde(untagged)]",
                    ));
                }
                let label = serde.label(variant)?;
                if variant
                    .attrs
                    .iter()
                    .any(|attr| attr.path().is_ident("default"))
                {
                    default = quote! { ::std::option::Option::Some(#label) };
                }
                labels.push(label);
            }
            (
                quote! { ::std::convert::Infallible },
                quote! { Choice { labels: &[#(#labels),*], default: #default } },
            )
        }
        Data::Union(_) => return Err(Error::new(name.span(), "unions are not supported")),
    };
    Ok(quote! {
        impl #name { #consts }

        impl ::ananke_config_schema::ConfigSchema for #name {
            type Default = #default_type;
            const TYPE: ::ananke_config_schema::ConfigType =
                ::ananke_config_schema::ConfigType::#shape;
        }
    })
}

/// The `ConfigField` for a struct field, and its `DEFAULT_*` const if it
/// declares a default.
fn expand_field(field: &Field, container: &SerdeAttrs) -> Result<(TokenStream, TokenStream)> {
    let Some(ident) = &field.ident else {
        return Err(Error::new(
            field.span(),
            "a config table needs named fields",
        ));
    };
    let serde = SerdeAttrs::parse(&field.attrs)?;
    let schema = SchemaAttrs::parse(&field.attrs)?;
    let name = serde.rename.unwrap_or_else(|| ident.to_string());
    let (ty, docs, aliases) = (&field.ty, docs_of(&field.attrs), &serde.aliases);
    let (duration, flatten) = (schema.duration, serde.flatten);
    let inherits_defaults = schema.inherits_defaults;
    let serde_default = serde.default.is_some() || container.default.is_some();

    let mut default_const = TokenStream::new();
    let default = if let Some(value) = &schema.default {
        let const_name = format_ident!("DEFAULT_{}", ident.to_string().to_uppercase());
        let const_docs = format!("The value `{name}` takes when it is unset.");
        let const_type = if duration {
            quote! { u64 }
        } else {
            quote! { <#ty as ::ananke_config_schema::ConfigSchema>::Default }
        };
        default_const = quote! {
            #[doc = #const_docs]
            pub const #const_name: #const_type = #value;
        };
        if let Some(cell) = &schema.doc_default {
            quote! { Doc(#cell) }
        } else if duration {
            quote! { DurationMs(Self::#const_name) }
        } else {
            quote! { Value(|| ::std::string::ToString::to_string(&Self::#const_name)) }
        }
    } else if let Some(cell) = &schema.doc_default {
        quote! { Doc(#cell) }
    } else if let Some(Some(function)) = &serde.default {
        quote! { Value(|| ::std::string::ToString::to_string(&#function())) }
    } else {
        quote! { None }
    };

    let spec = quote! {
        ::ananke_config_schema::ConfigField {
            name: #name,
            aliases: &[#(#aliases),*],
            ty: <#ty as ::ananke_config_schema::ConfigSchema>::TYPE,
            docs: #docs,
            serde_default: #serde_default,
            flatten: #flatten,
            duration: #duration,
            inherits_defaults: #inherits_defaults,
            default: ::ananke_config_schema::ConfigDefault::#default,
        }
    };
    Ok((spec, default_const))
}

/// The type a variant carries, if any.
fn payload(variant: &Variant) -> Result<Option<&syn::Type>> {
    match &variant.fields {
        Fields::Unit => Ok(None),
        Fields::Unnamed(fields) if fields.unnamed.len() == 1 => Ok(Some(&fields.unnamed[0].ty)),
        _ => Err(Error::new(
            variant.span(),
            "a variant carries at most one unnamed value",
        )),
    }
}

/// The doc comment as rustdoc reads it: each line loses one leading space.
fn docs_of(attrs: &[Attribute]) -> String {
    let lines = attrs.iter().filter_map(|attr| {
        let Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Str(line),
            ..
        }) = &attr.meta.require_name_value().ok()?.value
        else {
            return None;
        };
        let line = line.value();
        attr.path()
            .is_ident("doc")
            .then(|| line.strip_prefix(' ').unwrap_or(&line).to_string())
    });
    lines.collect::<Vec<_>>().join("\n")
}

/// The `#[config_schema(...)]` metadata of one field.
#[derive(Default)]
struct SchemaAttrs {
    default: Option<Expr>,
    doc_default: Option<String>,
    inherits_defaults: bool,
    duration: bool,
}

impl SchemaAttrs {
    fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for attr in attrs
            .iter()
            .filter(|attr| attr.path().is_ident("config_schema"))
        {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("default") {
                    out.default = Some(meta.value()?.parse()?);
                } else if meta.path.is_ident("doc_default") {
                    out.doc_default = Some(meta.value()?.parse::<LitStr>()?.value());
                } else if meta.path.is_ident("inherits_defaults") {
                    out.inherits_defaults = true;
                } else if meta.path.is_ident("duration") {
                    out.duration = true;
                } else {
                    return Err(meta.error("unknown config_schema key"));
                }
                Ok(())
            })?;
        }
        Ok(out)
    }
}

/// The `#[serde(...)]` attributes of a container, field, or variant.
#[derive(Default)]
struct SerdeAttrs {
    /// `Some(None)` for a bare `default`, `Some(Some(f))` for `default = "f"`.
    default: Option<Option<ExprPath>>,
    aliases: Vec<String>,
    rename: Option<String>,
    rename_all: Option<LitStr>,
    tag: Option<String>,
    flatten: bool,
    untagged: bool,
}

impl SerdeAttrs {
    /// An attribute outside this set could change the format in a way the
    /// schema would not show, so it is an error.
    fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for attr in attrs.iter().filter(|attr| attr.path().is_ident("serde")) {
            attr.parse_nested_meta(|meta| {
                let string = || meta.value()?.parse::<LitStr>();
                if meta.path.is_ident("default") {
                    out.default = Some(match meta.input.peek(Token![=]) {
                        true => Some(string()?.parse()?),
                        false => None,
                    });
                } else if meta.path.is_ident("alias") {
                    out.aliases.push(string()?.value());
                } else if meta.path.is_ident("rename") {
                    out.rename = Some(string()?.value());
                } else if meta.path.is_ident("rename_all") {
                    out.rename_all = Some(string()?);
                } else if meta.path.is_ident("tag") {
                    out.tag = Some(string()?.value());
                } else if meta.path.is_ident("flatten") {
                    out.flatten = true;
                } else if meta.path.is_ident("untagged") {
                    out.untagged = true;
                } else if !meta.path.is_ident("deny_unknown_fields") {
                    return Err(meta.error("ConfigSchema does not understand this serde attribute"));
                }
                Ok(())
            })?;
        }
        Ok(out)
    }

    /// How a variant of an enum with these attributes is spelled.
    fn label(&self, variant: &Variant) -> Result<String> {
        if let Some(rename) = Self::parse(&variant.attrs)?.rename {
            return Ok(rename);
        }
        let name = variant.ident.to_string();
        let Some(style) = &self.rename_all else {
            return Ok(name);
        };
        let separator = match style.value().as_str() {
            "lowercase" => "",
            "snake_case" => "_",
            "kebab-case" => "-",
            _ => {
                return Err(Error::new(
                    style.span(),
                    "ConfigSchema does not understand this case",
                ));
            }
        };
        let mut label = String::new();
        for (index, ch) in name.char_indices() {
            if index > 0 && ch.is_uppercase() {
                label.push_str(separator);
            }
            label.extend(ch.to_lowercase());
        }
        Ok(label)
    }
}

#[cfg(test)]
mod tests {
    use syn::parse_quote;

    use super::*;

    /// Each input would otherwise describe the format wrongly.
    #[test]
    fn rejects_what_it_cannot_describe() {
        let cases: [(DeriveInput, &str); 5] = [
            (
                parse_quote! { struct S { #[config_schema(defualt = 1)] a: Option<u32> } },
                "unknown config_schema key",
            ),
            (
                parse_quote! { struct S { #[serde(skip)] a: u32 } },
                "does not understand this serde attribute",
            ),
            (
                parse_quote! { #[serde(rename_all = "camelCase")] enum E { A } },
                "does not understand this case",
            ),
            (parse_quote! { enum E { A(u32) } }, "an enum with payloads"),
            (parse_quote! { struct S(u32); }, "needs named fields"),
        ];
        for (input, expected) in cases {
            let error = expand(&input).expect_err("rejected").to_string();
            assert!(error.contains(expected), "{error}");
        }
    }
}
