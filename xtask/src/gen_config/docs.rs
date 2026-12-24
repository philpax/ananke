//! Fill in the config field tables in the pages under `docs/`.
//!
//! The pages are hand-written except for these tables. A
//! `<!-- fields: A B -->` marker names the config types whose fields the table
//! below it lists, and everything else is left alone. Every type in the format
//! must be named by exactly one marker, so a new one cannot go undocumented and
//! no field is described in two places.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

use ananke_config::docs::fmt_duration_ms;
use ananke_config_schema::{ConfigDefault, ConfigField, ConfigStruct, ConfigType};

use crate::gen_config::one_line;

const MARKER: &str = "<!-- fields: ";

/// A page's path and its text.
pub type Page = (PathBuf, String);

/// Rewrite the table under each marker in `pages`, and return the pages that
/// have one.
pub fn render(pages: Vec<Page>, root: &'static ConfigStruct) -> Result<Vec<Page>, String> {
    let mut tables = BTreeMap::new();
    collect_tables(root, &mut tables);

    let mut documented = BTreeSet::new();
    let mut rendered = Vec::new();
    for (path, text) in pages {
        if text.lines().any(|line| line.starts_with(MARKER)) {
            let text = render_page(&text, &tables, &mut documented)
                .map_err(|error| format!("{}: {error}", path.display()))?;
            rendered.push((path, text));
        }
    }

    match tables.keys().find(|name| !documented.contains(*name)) {
        Some(name) => Err(format!(
            "no page under docs/ has a `{MARKER}{name} -->` marker"
        )),
        None => Ok(rendered),
    }
}

/// Rewrite the tables of one page, adding the types it names to `documented`.
fn render_page(
    page: &str,
    tables: &BTreeMap<&'static str, String>,
    documented: &mut BTreeSet<&'static str>,
) -> Result<String, String> {
    let mut out = String::with_capacity(page.len());
    let mut lines = page.lines().peekable();
    while let Some(line) = lines.next() {
        out.push_str(line);
        out.push('\n');
        let Some(names) = line.strip_prefix(MARKER) else {
            continue;
        };
        out.push_str("\n| Field | Type | Default | Description |\n| --- | --- | --- | --- |\n");
        for name in names.trim_end_matches("-->").split_whitespace() {
            let (name, rows) = tables
                .get_key_value(name)
                .ok_or_else(|| format!("a marker names `{name}`, which is not a config type"))?;
            if !documented.insert(name) {
                return Err(format!("a second marker names `{name}`"));
            }
            out.push_str(rows);
        }
        while lines
            .next_if(|line| line.is_empty() || line.starts_with('|'))
            .is_some()
        {}
        if lines.peek().is_some() {
            out.push('\n');
        }
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    const INNER: ConfigStruct = ConfigStruct {
        name: "Inner",
        fields: &[],
    };
    const ROOT: ConfigStruct = ConfigStruct {
        name: "Root",
        fields: &[field("outer", ConfigType::Struct(&OUTER))],
    };
    const OUTER: ConfigStruct = ConfigStruct {
        name: "Outer",
        fields: &[field("inner", ConfigType::Struct(&INNER))],
    };

    fn pages(texts: &[&str]) -> Vec<Page> {
        let name = |i| PathBuf::from(format!("{i}.md"));
        let page = |(i, text): (usize, &&str)| (name(i), text.to_string());
        texts.iter().enumerate().map(page).collect()
    }

    #[test]
    fn tables_are_filled_in_on_every_page_that_has_a_marker() {
        let source = pages(&[
            "# A\n\n<!-- fields: Outer -->\n\n| stale |\n\nText.\n",
            "# No tables here\n",
            "<!-- fields: Inner -->\n",
        ]);
        let rendered = render(source, &ROOT).unwrap();
        let paths: Vec<_> = rendered.iter().map(|(path, _)| path.clone()).collect();
        assert_eq!(paths, [PathBuf::from("0.md"), PathBuf::from("2.md")]);
        assert!(rendered[0].1.contains("| `inner` | table |"));
        assert!(!rendered[0].1.contains("stale"));
        assert!(rendered[0].1.ends_with("|\n\nText.\n"));
    }

    #[test]
    fn a_type_without_a_marker_is_an_error() {
        let error = render(pages(&["<!-- fields: Outer -->\n"]), &ROOT).unwrap_err();
        assert!(error.contains("`<!-- fields: Inner -->`"), "{error}");
    }

    #[test]
    fn a_type_with_two_markers_is_an_error() {
        let source = pages(&["<!-- fields: Outer Inner -->\n", "<!-- fields: Inner -->\n"]);
        let error = render(source, &ROOT).unwrap_err();
        assert!(
            error.contains("1.md") && error.contains("`Inner`"),
            "{error}"
        );
    }

    #[test]
    fn a_marker_for_an_unknown_type_is_an_error() {
        let error = render(pages(&["<!-- fields: Gone -->\n"]), &ROOT).unwrap_err();
        assert!(error.contains("`Gone`"), "{error}");
    }

    const fn field(name: &'static str, ty: ConfigType) -> ConfigField {
        ConfigField {
            name,
            aliases: &[],
            ty,
            docs: "",
            serde_default: false,
            flatten: false,
            duration: false,
            inherits_defaults: false,
            default: ConfigDefault::None,
        }
    }
}
