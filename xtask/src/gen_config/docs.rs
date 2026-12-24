//! Fill in the field tables of `docs/configuration.md`.
//!
//! The guide is hand-written except for its tables. A `<!-- fields: A B -->`
//! marker names the config types whose fields the table below it lists, and
//! everything else is left alone. Every type in the format must be named by a
//! marker, so a new one cannot go undocumented.

use std::collections::{BTreeMap, BTreeSet};

use ananke_config::docs::fmt_duration_ms;
use ananke_config_schema::{ConfigDefault, ConfigField, ConfigStruct, ConfigType};

use crate::gen_config::one_line;

const MARKER: &str = "<!-- fields: ";

/// Rewrite the table under each marker in `guide`.
pub fn render(guide: &str, root: &'static ConfigStruct) -> Result<String, String> {
    let mut tables = BTreeMap::new();
    collect_tables(root, &mut tables);

    let mut out = String::with_capacity(guide.len());
    let mut documented = BTreeSet::new();
    let mut lines = guide.lines().peekable();
    while let Some(line) = lines.next() {
        out.push_str(line);
        out.push('\n');
        let Some(names) = line.strip_prefix(MARKER) else {
            continue;
        };
        out.push_str("\n| Field | Type | Default | Description |\n| --- | --- | --- | --- |\n");
        for name in names.trim_end_matches("-->").split_whitespace() {
            let rows = tables
                .get(name)
                .ok_or_else(|| format!("the guide names `{name}`, which is not a config type"))?;
            out.push_str(rows);
            documented.insert(name);
        }
        while lines
            .next_if(|line| line.is_empty() || line.starts_with('|'))
            .is_some()
        {}
        if lines.peek().is_some() {
            out.push('\n');
        }
    }

    match tables.keys().find(|name| !documented.contains(*name)) {
        Some(name) => Err(format!(
            "docs/configuration.md needs a `{MARKER}{name} -->` marker"
        )),
        None => Ok(out),
    }
}

/// Render the rows of every type below `table`, by type name.
fn collect_tables(table: &ConfigStruct, out: &mut BTreeMap<&'static str, String>) {
    for field in table.fields {
        let mut ty = field.ty;
        while let ConfigType::Option(inner)
        | ConfigType::List(inner)
        | ConfigType::Map(inner)
        | ConfigType::Toggle(inner) = ty
        {
            ty = *inner;
        }
        match ty {
            ConfigType::Struct(table) => {
                let rows = table.fields.iter().filter(|field| !field.flatten);
                out.insert(table.name, rows.map(field_row).collect());
                collect_tables(table, out);
            }
            ConfigType::Tagged(tagged) => {
                let labels: Vec<_> = tagged.variants.iter().map(|(label, _)| *label).collect();
                let labels = format!("`\"{}\"`", labels.join("\"` or `\""));
                out.insert(
                    tagged.name,
                    row(tagged.tag, "string", "*required*", &format!("{labels}.")),
                );
                for (_, table) in tagged
                    .variants
                    .iter()
                    .filter(|(_, table)| !table.fields.is_empty())
                {
                    let rows = table.fields.iter().filter(|field| !field.flatten);
                    out.insert(table.name, rows.map(field_row).collect());
                    collect_tables(table, out);
                }
            }
            _ => {}
        }
    }
}

fn row(name: &str, ty: &str, default: &str, description: &str) -> String {
    let description = description.replace('|', "\\|");
    format!("| `{name}` | {ty} | {default} | {description} |\n")
}

fn field_row(field: &ConfigField) -> String {
    let ty = match field.duration {
        true => "duration string".to_string(),
        false => type_name(field.ty),
    };
    row(field.name, &ty, &default_cell(field), &one_line(field.docs))
}

fn type_name(ty: ConfigType) -> String {
    match ty {
        ConfigType::Primitive(name) => name.to_string(),
        ConfigType::String | ConfigType::Choice { .. } => "string".to_string(),
        ConfigType::Path => "path".to_string(),
        ConfigType::Value => "toml value".to_string(),
        ConfigType::Option(inner) => type_name(*inner),
        ConfigType::List(item) => format!("array of {}", type_name(*item)),
        ConfigType::Map(value) => format!("map string → {}", type_name(*value)),
        ConfigType::Toggle(_) => "bool or table".to_string(),
        ConfigType::Struct(_) | ConfigType::Tagged(_) => "table".to_string(),
        ConfigType::Untagged(types) => {
            let names: Vec<_> = types.iter().copied().map(type_name).collect();
            names.join(" or ")
        }
    }
}

fn default_cell(field: &ConfigField) -> String {
    let cell = match (&field.default, field.ty) {
        (ConfigDefault::Doc(cell), _) => cell.to_string(),
        (ConfigDefault::Value(value), _) => format!("`{}`", value()),
        (ConfigDefault::DurationMs(ms), _) => format!("`{}`", fmt_duration_ms(*ms)),
        (ConfigDefault::None, _) if field.is_required() => "*required*".to_string(),
        (ConfigDefault::None, ConfigType::Primitive("bool")) => "`false`".to_string(),
        (ConfigDefault::None, ty) => match ty.non_optional() {
            ConfigType::Choice {
                default: Some(label),
                ..
            } => format!("`\"{label}\"`"),
            _ => "none".to_string(),
        },
    };
    match field.inherits_defaults {
        true => format!("{cell} (or `[defaults]` value)"),
        false => cell,
    }
}
