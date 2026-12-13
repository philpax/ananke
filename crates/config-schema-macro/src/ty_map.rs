//! Type mapping and code emission: field iteration, the closed type
//! vocabulary, spec const emission, default-const emission, and the
//! `SerdeFn` wrappers.

use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, format_ident, quote};
use syn::{
    Data, DeriveInput, Error, Expr, Fields, GenericArgument, Lit, PathArguments, Result, Type,
};

use crate::{docs_of, schema_attr::SchemaAttrs, serde_attr::SerdeAttrs};

/// The cfg gate the spec emission carries. The host crate declares the
/// feature; the derive writes the gate itself so a spec can never exist
/// without it.
const SCHEMA_FEATURE: &str = "config-schema";

struct Ctx;

impl Ctx {
    /// `::ananke_config_schema::<name>` — expansion happens inside
    /// `ananke-config`, which depends on `ananke-config-schema`, so the extern
    /// crate name is in scope.
    fn p(&self, name: &str) -> syn::Path {
        syn::parse_str(&format!("::ananke_config_schema::{name}")).expect("valid path")
    }

    fn config_type(&self) -> syn::Path {
        self.p("ConfigType")
    }
}

/// Expand the derive for one struct or enum.
pub fn expand_struct_or_enum(input: &DeriveInput) -> Result<TokenStream> {
    let ctx = Ctx;
    let type_name = input.ident.to_string();
    let type_ident = &input.ident;
    let schema_const = format_ident!("SCHEMA_{}", screaming_snake(&type_name));
    let serde = SerdeAttrs::from_attrs(&input.attrs)?;

    let mut always: Vec<TokenStream> = Vec::new();
    let mut gated: Vec<TokenStream> = Vec::new();

    let spec_ref_variant = match &input.data {
        Data::Struct(data) => {
            let fields = named_fields(&data.fields, &type_name)?;
            let mut field_tokens: Vec<TokenStream> = Vec::new();
            for field in fields {
                let (spec, tokens) = field_spec(&ctx, &type_name, field)?;
                field_tokens.push(spec);
                always.extend(tokens.always);
                gated.extend(tokens.wrappers);
            }
            let docs = docs_of(&input.attrs);
            let spec = ctx.p("ConfigStructSpec");
            gated.push(quote! {
                #[cfg(feature = #SCHEMA_FEATURE)]
                #[doc = concat!("The config schema for `", stringify!(#type_ident), "`.")]
                pub const #schema_const: &#spec = &#spec {
                    name: #type_name,
                    docs: #docs,
                    fields: &[#(#field_tokens),*],
                };
            });
            quote! { Struct(#schema_const) }
        }
        Data::Enum(data) => {
            let docs = docs_of(&input.attrs);
            let (kind_tokens, wrappers, tokens) =
                enum_kind(&ctx, &type_name, &serde, &data.variants)?;
            always.extend(tokens);
            gated.extend(wrappers);
            let spec = ctx.p("ConfigEnumSpec");
            gated.push(quote! {
                #[cfg(feature = #SCHEMA_FEATURE)]
                #[doc = concat!("The config schema for `", stringify!(#type_ident), "`.")]
                pub const #schema_const: &#spec = &#spec {
                    name: #type_name,
                    docs: #docs,
                    kind: #kind_tokens,
                };
            });
            quote! { Enum(#schema_const) }
        }
        Data::Union(u) => {
            return Err(Error::new_spanned(
                u.union_token,
                "ConfigSchema does not support unions",
            ));
        }
    };

    // The marker impl, gated with the spec it points at. An `impl` cannot
    // live inside a `const _` block, so the gate rides on the impl item
    // itself.
    let trait_path = ctx.p("ConfigSchema");
    let ref_path = ctx.p("ConfigSpecRef");
    gated.push(quote! {
        #[cfg(feature = #SCHEMA_FEATURE)]
        impl #trait_path for #type_ident {
            const SCHEMA: &'static #ref_path = &#ref_path::#spec_ref_variant;
        }
    });

    let mut out = TokenStream::new();
    out.extend(always);
    out.extend(gated);
    Ok(out)
}

struct FieldTokens {
    always: Vec<TokenStream>,
    wrappers: Vec<TokenStream>,
}

fn named_fields<'a>(fields: &'a Fields, type_name: &str) -> Result<Vec<&'a syn::Field>> {
    match fields {
        Fields::Named(named) => Ok(named.named.iter().collect()),
        Fields::Unit => Ok(Vec::new()),
        Fields::Unnamed(_) => Err(Error::new(
            Span::call_site(),
            format!(
                "ConfigSchema derive on `{type_name}`: tuple structs are not in the wire format (named fields only)"
            ),
        )),
    }
}

fn field_spec(
    ctx: &Ctx,
    struct_name: &str,
    field: &syn::Field,
) -> Result<(TokenStream, FieldTokens)> {
    let ident = field.ident.as_ref().expect("named field");
    let field_name = ident.to_string();
    let serde = SerdeAttrs::from_attrs(&field.attrs)?;
    let schema = SchemaAttrs::from_attrs(&field.attrs)?;
    let docs = docs_of(&field.attrs);
    let wire_name = serde.rename.clone().unwrap_or_else(|| field_name.clone());
    let required = !is_option_ty(&field.ty) && !serde.default && serde.default_fn.is_none();

    let mut tokens = FieldTokens {
        always: Vec::new(),
        wrappers: Vec::new(),
    };

    // The default classification. `effective_default` + `doc_default` together
    // is an authoring error: the field has exactly one default source.
    let (default_tokens, _value_tokens) = match (&schema.effective_default, &schema.doc_default) {
        (Some(_), Some(_)) => {
            return Err(Error::new_spanned(
                ident,
                format!(
                    "field `{struct_name}.{field_name}` declares both effective_default and \
                     doc_default; a field has exactly one default source"
                ),
            ));
        }
        (Some(expr), None) => {
            let value =
                check_effective_shape(struct_name, &field_name, &field.ty, schema.duration, expr)?;
            let const_name = format_ident!(
                "EFFECTIVE_DEFAULT_{}_{}",
                screaming_snake(struct_name),
                screaming_snake(&field_name)
            );
            let ann = effective_const_annotation(&field.ty, schema.duration, expr);
            tokens.always.push(quote! {
                #[doc = concat!("The effective default for `", stringify!(#ident), "` (see `#[config_schema(effective_default = ...)]`).")]
                pub const #const_name: #ann = #expr;
            });
            (
                quote! { ::ananke_config_schema::ConfigDefault::Value(#value) },
                Some(value),
            )
        }
        (None, Some(cell)) => (
            quote! { ::ananke_config_schema::ConfigDefault::Doc(#cell) },
            None,
        ),
        (None, None) => {
            if let Some(fn_name) = &serde.default_fn {
                let wrapper = format_ident!(
                    "serde_default_{}_{}",
                    screaming_snake(struct_name),
                    screaming_snake(&field_name)
                );
                let fn_ident: Ident = syn::parse_str(fn_name).map_err(|_| {
                    Error::new_spanned(
                        ident,
                        format!(
                            "serde default fn `{fn_name}` on `{struct_name}.{field_name}` is not a plain identifier"
                        ),
                    )
                })?;
                tokens.wrappers.push(quote! {
                    #[cfg(feature = #SCHEMA_FEATURE)]
                    pub(crate) fn #wrapper() -> String {
                        #fn_ident().to_string()
                    }
                });
                (
                    quote! { ::ananke_config_schema::ConfigDefault::SerdeFn(#wrapper) },
                    None,
                )
            } else if serde.default {
                (
                    quote! { ::ananke_config_schema::ConfigDefault::SerdeBare },
                    None,
                )
            } else {
                (quote! { ::ananke_config_schema::ConfigDefault::None }, None)
            }
        }
    };

    let ty_tokens = map_type(ctx, &field.ty, schema.toggle, struct_name, &field_name)?;

    let field_path = ctx.p("ConfigFieldSpec");
    let aliases: Vec<TokenStream> = serde.aliases.iter().map(|a| quote! { #a }).collect();
    let validate_required = match &schema.validate_required {
        Some(note) => quote! { Some(#note) },
        None => quote! { None },
    };
    let inherits = schema.inherits_defaults;
    let flatten = serde.flatten;
    let serde_default = serde.default;
    let serde_default_fn = serde.default_fn.is_some();
    let duration = schema.duration;
    let spec = quote! {
        #field_path {
            schema_name: #wire_name,
            aliases: &[#(#aliases),*],
            ty: #ty_tokens,
            required: #required,
            default: #default_tokens,
            docs: #docs,
            serde_default: #serde_default,
            serde_default_fn: #serde_default_fn,
            flatten: #flatten,
            duration: #duration,
            validate_required: #validate_required,
            inherits_defaults: #inherits,
        }
    };
    Ok((spec, tokens))
}

fn enum_kind(
    ctx: &Ctx,
    type_name: &str,
    serde: &SerdeAttrs,
    variants: &syn::punctuated::Punctuated<syn::Variant, syn::Token![,]>,
) -> Result<(TokenStream, Vec<TokenStream>, Vec<TokenStream>)> {
    let wrappers: Vec<TokenStream> = Vec::new();
    let always: Vec<TokenStream> = Vec::new();
    let mut variant_tokens: Vec<TokenStream> = Vec::new();

    let is_untagged = serde.untagged;
    let rename_all = serde.rename_all.as_deref();

    for variant in variants {
        let vname = variant.ident.to_string();
        let label = if is_untagged {
            vname.clone()
        } else {
            apply_rename_all(&vname, rename_all)
        };
        let (payload_tokens, payload_type_tokens) = match &variant.fields {
            Fields::Unit => (quote! { None }, quote! { None }),
            Fields::Named(named) => {
                // Struct-like variants are not in the wire format; resolve
                // their fields for completeness as a payload struct spec is
                // not representable inline — fail closed instead.
                let _ = named;
                return Err(Error::new_spanned(
                    &variant.ident,
                    format!(
                        "enum `{type_name}` variant `{vname}` is struct-like; the wire format has no struct-shaped variants"
                    ),
                ));
            }
            Fields::Unnamed(unnamed) => {
                let Some(inner) = unnamed.unnamed.iter().next() else {
                    return Err(Error::new_spanned(
                        &variant.ident,
                        format!("variant `{type_name}::{vname}` has an empty tuple payload"),
                    ));
                };
                if unnamed.unnamed.len() != 1 {
                    return Err(Error::new_spanned(
                        &variant.ident,
                        format!(
                            "variant `{type_name}::{vname}` has {} payload elements; the wire format carries at most one",
                            unnamed.unnamed.len()
                        ),
                    ));
                }
                let peeled = peel_box(&inner.ty);
                if let Some(inner_ty) = type_last_ident(peeled) {
                    // A struct payload becomes the variant's field list via
                    // its spec; anything else is a scalar payload type.
                    if is_struct_ref(ctx, peeled, &inner_ty) {
                        let s = struct_spec_expr(ctx, peeled);
                        (quote! { Some(#s) }, quote! { None })
                    } else {
                        let pt = map_type(ctx, peeled, false, type_name, &vname)?;
                        (quote! { None }, quote! { Some(#pt) })
                    }
                } else {
                    let pt = map_type(ctx, peeled, false, type_name, &vname)?;
                    (quote! { None }, quote! { Some(#pt) })
                }
            }
        };
        let var_path = ctx.p("ConfigVariant");
        let is_default = variant.attrs.iter().any(|a| a.path().is_ident("default"));
        variant_tokens.push(quote! {
            #var_path {
                name: #vname,
                label: #label,
                is_default: #is_default,
                payload: #payload_tokens,
                payload_type: #payload_type_tokens,
            }
        });
    }

    let enum_path = ctx.p("ConfigEnumKind");
    let kind_tokens = if is_untagged {
        quote! { #enum_path::Untagged { variants: &[#(#variant_tokens),*] } }
    } else if let Some(tag) = &serde.tag {
        quote! { #enum_path::Tagged { tag: #tag, variants: &[#(#variant_tokens),*] } }
    } else {
        // No tag and not untagged is serde's default externally-tagged form;
        // in the wire format that shape only makes sense for a payload-free
        // enum spelled as a bare string, so the derive records it as plain.
        quote! { #enum_path::Plain { variants: &[#(#variant_tokens),*] } }
    };
    Ok((kind_tokens, wrappers, always))
}

/// Peel one `Box<T>` wrapper; the variant payloads box their struct.
fn peel_box(ty: &Type) -> &Type {
    if let Type::Path(tp) = ty
        && tp.qself.is_none()
        && tp.path.segments.len() == 1
        && tp.path.segments[0].ident == "Box"
        && let PathArguments::AngleBracketed(args) = &tp.path.segments[0].arguments
        && let Some(GenericArgument::Type(inner)) = args.args.first()
    {
        return inner;
    }
    ty
}

/// The last path segment's identifier, for a bare or qualified path type.
fn type_last_ident(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(tp) => tp.path.segments.last().map(|s| s.ident.to_string()),
        _ => None,
    }
}

/// True when `ty` names a struct the derive must reference by spec. The
/// derive has no cross-crate type information, so recognition is textual:
/// every path type outside the closed leaf/container vocabulary is assumed
/// to name a deriving type, and the emitted `<T as ConfigSchema>::SCHEMA`
/// reference makes a wrong guess a rustc error at the use site. Tagged-enum
/// payloads and nested tables are exactly this set.
fn is_struct_ref(_ctx: &Ctx, _ty: &Type, last: &str) -> bool {
    // A tuple-variant payload is a struct iff its last segment is not in the
    // closed leaf/container vocabulary. A struct payload is recorded as the
    // variant's payload spec; anything else is the payload type.
    !PRIMITIVES.contains(&last)
        && !matches!(
            last,
            "String"
                | "SmolStr"
                | "PathBuf"
                | "Value"
                | "Option"
                | "Vec"
                | "BTreeMap"
                | "Box"
                | "Toggle"
        )
}

/// The spec expression for a struct-typed path: the nested type's spec,
/// promoted from its `SCHEMA` associated const.
fn struct_spec_expr(_ctx: &Ctx, ty: &Type) -> TokenStream {
    // Match on the nested type's ConfigSpecRef to pull the struct spec out.
    // Written as a const-block match so it evaluates in const context.
    let ty_tokens = ty.to_token_stream();
    quote! {
        match < #ty_tokens as ::ananke_config_schema::ConfigSchema>::SCHEMA {
            ::ananke_config_schema::ConfigSpecRef::Struct(s) => s,
            ::ananke_config_schema::ConfigSpecRef::Enum(_) => panic!("expected a struct payload"),
        }
    }
}

const PRIMITIVES: &[&str] = &[
    "bool", "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize", "f32", "f64",
];

/// Map a field type token into a `ConfigType` expression.
///
/// `toggle` is the explicit `#[config_schema(toggle)]` marker: the type must
/// be `Toggle<T>` (optionally under `Option<...>`), and the payload spec is
/// `<T as ConfigSchema>::SCHEMA`'s struct. Without the marker, a `Toggle`
/// type is an unmappable-type error naming the fix.
fn map_type(
    ctx: &Ctx,
    ty: &Type,
    toggle: bool,
    struct_name: &str,
    field_name: &str,
) -> Result<TokenStream> {
    let ct = ctx.config_type();

    if toggle {
        return map_toggle(ctx, ty, struct_name, field_name);
    }

    let Type::Path(tp) = ty else {
        return Err(Error::new_spanned(
            ty,
            format!(
                "unmappable field type on `{struct_name}.{field_name}`: `{}` is not in the closed type vocabulary (primitives, String, SmolStr, PathBuf, toml::Value, Vec, BTreeMap, Option, Box, Toggle via #[config_schema(toggle)], or a deriving type)",
                ty.to_token_stream()
            ),
        ));
    };
    let last = tp
        .path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    let args: Vec<&GenericArgument> = match &tp.path.segments.last().map(|s| &s.arguments) {
        Some(PathArguments::AngleBracketed(ab)) => ab.args.iter().collect(),
        _ => Vec::new(),
    };
    let arg_ty = |i: usize| -> Result<&Type> {
        match args.get(i) {
            Some(GenericArgument::Type(t)) => Ok(t),
            _ => Err(Error::new_spanned(
                ty,
                format!(
                    "unmappable field type on `{struct_name}.{field_name}`: `{last}` is missing its generic argument {i}"
                ),
            )),
        }
    };

    match last.as_str() {
        "Option" => {
            let inner = map_type(ctx, arg_ty(0)?, false, struct_name, field_name)?;
            Ok(quote! { &#ct::Option(#inner) })
        }
        "Vec" => {
            let inner = map_type(ctx, arg_ty(0)?, false, struct_name, field_name)?;
            Ok(quote! { &#ct::List(#inner) })
        }
        "BTreeMap" => {
            let key = map_type(ctx, arg_ty(0)?, false, struct_name, field_name)?;
            let value = map_type(ctx, arg_ty(1)?, false, struct_name, field_name)?;
            Ok(quote! { &#ct::Map { key: #key, value: #value } })
        }
        "Box" => map_type(ctx, arg_ty(0)?, false, struct_name, field_name),
        _ if last == "Toggle" || last.ends_with("Toggle") => Err(Error::new_spanned(
            ty,
            format!(
                "field `{struct_name}.{field_name}` has type `Toggle<...>`: mark it #[config_schema(toggle)] so the derive records the settings payload"
            ),
        )),
        "String" | "SmolStr" => Ok(quote! { &#ct::Str }),
        "PathBuf" => Ok(quote! { &#ct::PathBuf }),
        "Value" if tp.path.segments.len() >= 2 => {
            // `toml::Value`.
            let segs: Vec<String> = tp
                .path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .collect();
            if segs.len() >= 2 && segs[segs.len() - 2] == "toml" {
                Ok(quote! { &#ct::TomlValue })
            } else {
                Ok(struct_or_enum_ref(ctx, ty, struct_name, field_name))
            }
        }
        _ if PRIMITIVES.contains(&last.as_str()) => Ok(quote! { &#ct::Primitive(#last) }),
        _ => Ok(struct_or_enum_ref(ctx, ty, struct_name, field_name)),
    }
}

/// The `<T as ConfigSchema>::SCHEMA`-promoted reference for a nested deriving
/// type token. The match pieces are const-promotable (see the crate docs).
fn struct_or_enum_ref(ctx: &Ctx, ty: &Type, _struct_name: &str, _field_name: &str) -> TokenStream {
    let ct = ctx.config_type();
    let ty_tokens = ty.to_token_stream();
    // `&spec_type::<T>()` promotes T's SCHEMA into the matching ConfigType
    // variant; a non-deriving T is a rustc error at this use site.
    let _ = ct;
    quote! { & ::ananke_config_schema::spec_type::<#ty_tokens>() }
}

/// Map a `toggle`-marked field type.
fn map_toggle(ctx: &Ctx, ty: &Type, struct_name: &str, field_name: &str) -> Result<TokenStream> {
    let ct = ctx.config_type();
    let inner = unwrap_option(ty);
    let Type::Path(tp) = inner else {
        return Err(toggle_error(ty, struct_name, field_name));
    };
    let last = tp
        .path
        .segments
        .last()
        .map(|s| s.ident.to_string())
        .unwrap_or_default();
    if last != "Toggle" && !last.ends_with("Toggle") {
        return Err(toggle_error(ty, struct_name, field_name));
    }
    let Some(seg) = tp.path.segments.last() else {
        return Err(toggle_error(ty, struct_name, field_name));
    };
    let payload_ty = match &seg.arguments {
        PathArguments::AngleBracketed(ab) => match ab.args.first() {
            Some(GenericArgument::Type(t)) => t,
            _ => return Err(toggle_error(ty, struct_name, field_name)),
        },
        _ => return Err(toggle_error(ty, struct_name, field_name)),
    };
    let payload = struct_spec_expr(ctx, payload_ty);
    let toggle_expr = quote! { &#ct::Toggle { payload: #payload } };
    if is_option_ty(ty) {
        Ok(quote! { &#ct::Option(&#toggle_expr) })
    } else {
        Ok(toggle_expr)
    }
}

fn toggle_error(ty: &Type, struct_name: &str, field_name: &str) -> Error {
    Error::new_spanned(
        ty,
        format!(
            "field `{struct_name}.{field_name}` is marked #[config_schema(toggle)] but its type `{}` is not Toggle<T> (or Option<Toggle<T>>)",
            ty.to_token_stream()
        ),
    )
}

/// Peel a top-level `Option<...>` if present.
fn unwrap_option(ty: &Type) -> &Type {
    if let Type::Path(tp) = ty
        && tp.qself.is_none()
        && tp.path.segments.last().is_some_and(|s| s.ident == "Option")
        && let Some(seg) = tp.path.segments.last()
        && let PathArguments::AngleBracketed(ab) = &seg.arguments
        && let Some(GenericArgument::Type(inner)) = ab.args.first()
    {
        return inner;
    }
    ty
}

fn is_option_ty(ty: &Type) -> bool {
    if let Type::Path(tp) = ty
        && tp.qself.is_none()
        && tp.path.segments.last().is_some_and(|s| s.ident == "Option")
        && let Some(seg) = tp.path.segments.last()
        && let PathArguments::AngleBracketed(ab) = &seg.arguments
    {
        return ab
            .args
            .first()
            .is_some_and(|a| matches!(a, GenericArgument::Type(_)));
    }
    false
}

/// The type annotation for an emitted `EFFECTIVE_DEFAULT_*` const: the
/// field's inner type (duration fields are `u64` ms; string-family fields
/// are `&'static str` because a `String` const is impossible).
fn effective_const_annotation(ty: &Type, duration: bool, expr: &TokenStream) -> TokenStream {
    if duration {
        return quote! { u64 };
    }
    // A string-literal default (on a string-family field, or on an
    // untagged-enum field whose string payload is the applied default)
    // annotates as `&'static str`; the validate site converts.
    if string_literal_value(expr).is_some() {
        return quote! { &'static str };
    }
    let inner = unwrap_option(ty);
    if is_string_family(ty) {
        return quote! { &'static str };
    }
    inner.to_token_stream()
}

/// Shape-check an `effective_default` expression against the field type and
/// produce its `ConfigValue` spec tokens. The emitted const's type is
/// inferred by rustc; this check is the derive-level net (AC.5).
fn check_effective_shape(
    struct_name: &str,
    field_name: &str,
    ty: &Type,
    duration: bool,
    expr: &TokenStream,
) -> Result<TokenStream> {
    let value_path =
        syn::parse_str::<syn::Path>("::ananke_config_schema::ConfigValue").expect("valid path");
    if duration {
        // Must be a `u64` ms path or literal: an integer literal or a path
        // whose last segment ends in `_MS` (the DEFAULT_*_MS convention). A
        // string literal here is the classic mismatch (AC.5).
        if is_int_literal(expr)
            || path_last_ends_with(expr, "_MS")
            || path_last_ends_with(expr, "_ms")
        {
            return Ok(quote! {
                #value_path::DurationMs(#expr as u64)
            });
        }
        return Err(Error::new(
            Span::call_site(),
            format!(
                "effective_default on duration field `{struct_name}.{field_name}` must be a u64 millisecond reference (a DEFAULT_*_MS constant or an integer literal), got `{expr}`"
            ),
        ));
    }
    let tokens = expr.to_string();
    if let Some(inner) = string_literal_value(expr) {
        // A string literal is valid on a string-family field, and on an
        // untagged-enum field whose string payload is the applied default
        // (e.g. `expert_offload = "off"`): the emitted const is a
        // `&'static str` either way, and the validate site converts.
        let is_enum_payload = inner_last_ident(ty).is_some_and(|last| {
            !PRIMITIVES.contains(&last.as_str())
                && !matches!(
                    last.as_str(),
                    "String"
                        | "SmolStr"
                        | "PathBuf"
                        | "Vec"
                        | "BTreeMap"
                        | "Option"
                        | "Box"
                        | "Toggle"
                        | "Value"
                )
        });
        if !is_string_family(ty) && !is_enum_payload {
            return Err(Error::new(
                Span::call_site(),
                format!(
                    "effective_default `\"{inner}\"` on `{struct_name}.{field_name}`: a string literal is only valid on a String/SmolStr field"
                ),
            ));
        }
        return Ok(quote! { #value_path::Str(#inner) });
    }
    if is_bool_literal(expr) {
        return Ok(quote! {
            #value_path::Bool(#expr)
        });
    }
    if is_float_literal(expr) {
        return Ok(quote! {
            #value_path::Float(#expr)
        });
    }
    if is_int_literal(expr) {
        return Ok(quote! {
            #value_path::Int(#expr as i64)
        });
    }
    if is_path_expr(expr) {
        // A path whose type rustc checks against the emitted const's
        // consumer. The spec value records the path's evaluation only when
        // it is an integer- or bool-shaped constant the walker can read;
        // the general case records the const's rendered form at docgen time
        // via the EFFECTIVE_DEFAULT const itself — but the spec is `'static`
        // data, so a path default records `Int`/`Bool`/`Float` by evaluating
        // the path in const context where possible, and otherwise the tokens
        // must be a literal. Path-shaped non-literal defaults are therefore
        // only supported for the u64-ms duration case and for string-family
        // `&'static str` constants, which the walker reads through
        // `ConfigValue::Str` below.
        if is_string_family(ty) {
            // A `&'static str` path: record it by naming the path. The spec
            // field is `&'static str`, so `<path>` promotes directly.
            return Ok(quote! { #value_path::Str(#expr) });
        }
        if is_int_field(ty) {
            return Ok(quote! { #value_path::Int(#expr as i64) });
        }
        if matches!(inner_last_ident(ty).as_deref(), Some("bool")) {
            return Ok(quote! { #value_path::Bool(#expr) });
        }
        if matches!(inner_last_ident(ty).as_deref(), Some("f32" | "f64")) {
            return Ok(quote! { #value_path::Float(#expr) });
        }
        return Err(Error::new(
            Span::call_site(),
            format!(
                "effective_default `{tokens}` on `{struct_name}.{field_name}`: a path expression is only valid on a String/SmolStr, bool, integer, or float field (duration fields take a u64-ms path)"
            ),
        ));
    }
    Err(Error::new(
        Span::call_site(),
        format!(
            "effective_default `{tokens}` on `{struct_name}.{field_name}` has an unsupported shape: expected a literal or a constant path"
        ),
    ))
}

fn inner_last_ident(ty: &Type) -> Option<String> {
    // Peel one `Option<...>` (by structure, not by reference identity) and
    // take the inner type's last path segment.
    let inner = if is_option_ty(ty) {
        unwrap_option(ty)
    } else {
        ty
    };
    type_last_ident(inner)
}

fn is_string_family(ty: &Type) -> bool {
    matches!(inner_last_ident(ty).as_deref(), Some("String" | "SmolStr"))
}

fn is_int_field(ty: &Type) -> bool {
    matches!(
        inner_last_ident(ty).as_deref(),
        Some("u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize")
    )
}

fn string_literal_value(tokens: &TokenStream) -> Option<String> {
    let ts: TokenStream = tokens.clone();
    let expr: Expr = syn::parse2(ts).ok()?;
    match expr {
        Expr::Lit(syn::ExprLit {
            lit: Lit::Str(lit), ..
        }) => Some(lit.value()),
        _ => None,
    }
}

fn is_bool_literal(tokens: &TokenStream) -> bool {
    let s = tokens.to_string();
    s == "true" || s == "false"
}

fn is_int_literal(tokens: &TokenStream) -> bool {
    syn::parse2::<syn::LitInt>(tokens.clone()).is_ok()
}

fn is_float_literal(tokens: &TokenStream) -> bool {
    syn::parse2::<syn::LitFloat>(tokens.clone()).is_ok()
}

fn is_path_expr(tokens: &TokenStream) -> bool {
    syn::parse2::<Expr>(tokens.clone()).is_ok_and(|e| matches!(e, Expr::Path(_) | Expr::Cast(_)))
}

fn path_last_ends_with(tokens: &TokenStream, suffix: &str) -> bool {
    syn::parse2::<syn::Path>(tokens.clone()).is_ok_and(|p| {
        p.segments
            .last()
            .is_some_and(|s| s.ident.to_string().ends_with(suffix))
    })
}

/// Serde's `rename_all` casing for the wire format's two cases.
fn apply_rename_all(name: &str, rename_all: Option<&str>) -> String {
    match rename_all {
        Some("kebab-case") => kebab_case(name),
        Some("snake_case") => snake_case(name),
        Some("lowercase") => name.to_lowercase(),
        _ => name.to_string(),
    }
}

/// `OnDemand` → `on_demand`: split on the camel-case boundaries, join with `_`.
fn snake_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 2);
    for (i, ch) in name.chars().enumerate() {
        if ch.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(ch.to_lowercase());
    }
    out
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

/// `RawServiceCommon` → `RAW_SERVICE_COMMON`; `host_ip` → `HOST_IP`.
fn screaming_snake(name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 2);
    for (i, ch) in name.chars().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 {
            out.push('_');
        }
        out.push(ch.to_ascii_uppercase());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn di(s: &str) -> syn::DeriveInput {
        syn::parse_str(s).expect("valid derive input")
    }

    #[test]
    fn doc_assembly_strips_one_space_and_keeps_bare_lines() {
        let input = di("/// First line.\n///\n/// Second paragraph.\nstruct S;\n");
        assert_eq!(
            crate::docs_of(&input.attrs),
            "First line.\n\nSecond paragraph."
        );
    }

    #[test]
    fn doc_assembly_keeps_indented_code_lines() {
        let input = di("/// - item\n///   indented continuation\nstruct S;\n");
        assert_eq!(
            crate::docs_of(&input.attrs),
            "- item\n  indented continuation"
        );
    }

    #[test]
    fn screaming_snake_splits_camel_and_keeps_fields() {
        assert_eq!(screaming_snake("RawServiceCommon"), "RAW_SERVICE_COMMON");
        assert_eq!(screaming_snake("host_ip"), "HOST_IP");
        assert_eq!(screaming_snake("min_uptime"), "MIN_UPTIME");
    }
}
