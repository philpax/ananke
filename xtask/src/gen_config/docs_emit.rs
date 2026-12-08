//! Render `docs/configuration.md` from the wire model and the hand-written
//! prose fragments.
//!
//! The section order and the prose placement mirror the guide's established
//! structure; only the field tables are generated, from the parse structs via
//! the wire model. Defaults, duration type hints, and required-ness come from
//! [`crate::gen_config::sidecar`], which is checked against the model so a
//! renamed field cannot leave a stale entry behind.
//!
//! The tables are more complete than the hand-written descriptor table they
//! replace: nested blocks gain parent rows (`metadata`, `devices`, `health`,
//! …), previously undocumented fields gain rows (the `RawIkSettings` knobs),
//! and serde tags (`template`, `kind`) get rows of their own.

use std::{collections::BTreeMap, fmt::Write as _};

use crate::gen_config::{
    model::{WireField, WireModel, WireStruct, WireType},
    sidecar::{self, DocDefault},
};

/// The hand-written prose fragments, interleaved with the generated tables.
pub struct ProseFragments {
    pub overview: &'static str,
    pub daemon: &'static str,
    pub openai_api: &'static str,
    pub defaults: &'static str,
    pub devices: &'static str,
    pub service_common: &'static str,
    pub service_lifecycle: &'static str,
    pub service_placement: &'static str,
    pub health: &'static str,
    pub resource_allocation: &'static str,
    pub filters: &'static str,
    pub metadata: &'static str,
    pub tracking: &'static str,
    pub auto_restart: &'static str,
    pub auto_restart_error_rate: &'static str,
    pub auto_restart_periodic: &'static str,
    pub auto_restart_ttft_stall: &'static str,
    pub auto_restart_generation_stall: &'static str,
    pub auto_restart_spec_collapse: &'static str,
    pub auto_restart_footer: &'static str,
    pub llama_cpp: &'static str,
    pub llama_cpp_runtime: &'static str,
    pub estimation: &'static str,
    pub sampling: &'static str,
    pub command: &'static str,
    pub openai_proxy: &'static str,
    pub container: &'static str,
    pub inheritance: &'static str,
}

/// One rendered table row.
struct Row {
    name: String,
    ty: String,
    default: String,
    description: String,
}

#[derive(Debug)]
pub enum Error {
    MissingStruct(String),
    Sidecar(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingStruct(name) => write!(f, "wire struct `{name}` is not in the model"),
            Self::Sidecar(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for Error {}

type Index<'a> = BTreeMap<&'a str, &'a WireStruct>;

fn build_index(model: &WireModel) -> Index<'_> {
    model
        .structs
        .values()
        .map(|s| (s.name.as_str(), s))
        .collect()
}

pub fn render(model: &WireModel, prose: &ProseFragments) -> Result<String, Error> {
    let index = build_index(model);
    let mut out = String::with_capacity(64 * 1024);

    write_prose(&mut out, prose.overview);
    emit_section(
        &mut out,
        "Daemon Settings",
        prose.daemon,
        table_for(&index, model, "DaemonConfig", None)?,
    );
    emit_section(
        &mut out,
        "OpenAI API Settings",
        prose.openai_api,
        table_for(&index, model, "OpenAiApiConfig", None)?,
    );

    writeln!(out, "## Global Defaults\n").unwrap();
    write_prose(&mut out, prose.defaults);
    emit_table(&mut out, &table_for(&index, model, "DefaultsConfig", None)?);
    writeln!(out).unwrap();

    // [devices]: the DevicesConfig table, then the nested CpuConfig block's
    // fields under a `cpu.` prefix.
    writeln!(out, "## Device Configuration\n").unwrap();
    write_prose(&mut out, prose.devices);
    let mut devices_rows = table_for_filtered(&index, model, "DevicesConfig", None, &["cpu"])?;
    devices_rows.extend(table_for(&index, model, "CpuConfig", Some("cpu."))?);
    emit_table(&mut out, &devices_rows);
    writeln!(out).unwrap();

    // Service configuration: common fields (plus the `template` tag), then the
    // lifecycle/placement prose and the placement table.
    writeln!(out, "## Service Configuration\n").unwrap();
    write_prose(&mut out, prose.service_common);
    let mut common_rows = table_for(&index, model, "RawServiceCommon", None)?;
    common_rows.splice(0..0, tag_row("template", model, "RawService"));
    emit_table(&mut out, &common_rows);
    writeln!(out).unwrap();
    write_prose(&mut out, prose.service_lifecycle);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawServiceDevices", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.service_placement);

    emit_subsection(
        &mut out,
        "Health Checks",
        prose.health,
        table_for(&index, model, "RawHealth", None)?,
    );
    emit_subsection(
        &mut out,
        "Resource Allocation",
        prose.resource_allocation,
        table_for(&index, model, "RawAllocation", None)?,
    );
    emit_subsection(
        &mut out,
        "Request Filters",
        prose.filters,
        table_for(&index, model, "RawFilters", None)?,
    );

    writeln!(out, "### Metadata\n").unwrap();
    write_prose(&mut out, prose.metadata);

    emit_subsection(
        &mut out,
        "Tracking",
        prose.tracking,
        table_for(&index, model, "RawTracking", None)?,
    );

    // Auto-restart: the policy table, then each trigger's sub-table.
    emit_subsection(
        &mut out,
        "Auto-restart",
        prose.auto_restart,
        table_for(&index, model, "RawAutoRestart", None)?,
    );
    write_prose(&mut out, prose.auto_restart_error_rate);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawErrorRateSettings", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.auto_restart_periodic);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawPeriodicSettings", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.auto_restart_ttft_stall);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawTtftStallSettings", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.auto_restart_generation_stall);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawGenerationStallSettings", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.auto_restart_spec_collapse);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawSpecCollapseSettings", None)?,
    );
    writeln!(out).unwrap();
    write_prose(&mut out, prose.auto_restart_footer);

    // Templates.
    writeln!(out, "## Templates\n").unwrap();
    writeln!(out, "### llama-cpp\n").unwrap();
    write_prose(&mut out, prose.llama_cpp);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawLlamaCppService", None)?,
    );
    writeln!(out).unwrap();
    // The `runtime` table: the `kind` discriminator plus the ik-llama knobs.
    writeln!(out, "#### Serving Runtime\n").unwrap();
    if !prose.llama_cpp_runtime.is_empty() {
        write_prose(&mut out, prose.llama_cpp_runtime);
    }
    let mut runtime_rows = tag_row("kind", model, "RawRuntime");
    runtime_rows.extend(table_for(&index, model, "RawIkSettings", None)?);
    emit_table(&mut out, &runtime_rows);
    writeln!(out).unwrap();
    writeln!(out, "#### Estimation Overrides\n").unwrap();
    write_prose(&mut out, prose.estimation);
    emit_table(
        &mut out,
        &table_for(&index, model, "EstimationConfig", None)?,
    );
    writeln!(out).unwrap();
    writeln!(out, "#### Sampling\n").unwrap();
    write_prose(&mut out, prose.sampling);
    emit_table(&mut out, &table_for(&index, model, "SamplingConfig", None)?);
    writeln!(out).unwrap();

    writeln!(out, "### command\n").unwrap();
    write_prose(&mut out, prose.command);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawCommandService", None)?,
    );
    writeln!(out).unwrap();
    emit_subsection(
        &mut out,
        "OpenAI Proxy",
        prose.openai_proxy,
        table_for(&index, model, "RawOpenAiProxy", None)?,
    );

    // Container workloads.
    writeln!(out, "## Container Workloads\n").unwrap();
    write_prose(&mut out, prose.container);
    emit_table(
        &mut out,
        &table_for(&index, model, "RawContainerConfig", None)?,
    );
    writeln!(out).unwrap();
    emit_subsection(
        &mut out,
        "Mounts",
        "",
        table_for(&index, model, "RawContainerMount", None)?,
    );
    emit_subsection(
        &mut out,
        "Extra publications",
        "",
        table_for(&index, model, "RawPortPublication", None)?,
    );

    writeln!(out, "## Service Inheritance\n").unwrap();
    write_prose(&mut out, prose.inheritance);

    // Collapse any triple+ newlines to double.
    while out.contains("\n\n\n") {
        out = out.replace("\n\n\n", "\n\n");
    }
    Ok(out)
}

fn emit_section(out: &mut String, title: &str, prose: &str, rows: Vec<Row>) {
    writeln!(out, "## {title}\n").unwrap();
    if !prose.is_empty() {
        write_prose(out, prose);
    }
    emit_table(out, &rows);
    writeln!(out).unwrap();
}

fn emit_subsection(out: &mut String, title: &str, prose: &str, rows: Vec<Row>) {
    writeln!(out, "### {title}\n").unwrap();
    if !prose.is_empty() {
        write_prose(out, prose);
    }
    emit_table(out, &rows);
    writeln!(out).unwrap();
}

fn write_prose(out: &mut String, s: &str) {
    writeln!(out, "{}\n", s.trim_end()).unwrap();
}

fn emit_table(out: &mut String, rows: &[Row]) {
    writeln!(out, "| Field | Type | Default | Description |").unwrap();
    writeln!(out, "| --- | --- | --- | --- |").unwrap();
    for r in rows {
        writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            r.name, r.ty, r.default, r.description
        )
        .unwrap();
    }
}

/// Render one struct's fields as a standalone markdown table. Exposed for the
/// fixture tests; the full guide interleaves these with the prose fragments.
#[cfg(test)]
pub(crate) fn struct_table_markdown(
    model: &WireModel,
    struct_name: &str,
    prefix: Option<&str>,
) -> Result<String, Error> {
    let index = build_index(model);
    let rows = table_for(&index, model, struct_name, prefix)?;
    let mut out = String::new();
    emit_table(&mut out, &rows);
    Ok(out)
}

/// The table rows for a struct's fields, skipping flattened fields (they are
/// not TOML keys of their own). `prefix` is prepended to each field name for a
/// struct folded into another's section. `exclude` names fields to skip.
fn table_for_filtered(
    index: &Index<'_>,
    model: &WireModel,
    struct_name: &str,
    prefix: Option<&str>,
    exclude: &[&str],
) -> Result<Vec<Row>, Error> {
    let s = index
        .get(struct_name)
        .ok_or_else(|| Error::MissingStruct(struct_name.to_string()))?;
    let mut rows = Vec::with_capacity(s.fields.len());
    for field in &s.fields {
        if field.attrs.flatten || exclude.contains(&field.wire_name.as_str()) {
            continue;
        }
        rows.push(row_for(model, struct_name, prefix, field)?);
    }
    Ok(rows)
}

fn table_for(
    index: &Index<'_>,
    model: &WireModel,
    struct_name: &str,
    prefix: Option<&str>,
) -> Result<Vec<Row>, Error> {
    table_for_filtered(index, model, struct_name, prefix, &[])
}

fn row_for(
    model: &WireModel,
    struct_name: &str,
    prefix: Option<&str>,
    field: &WireField,
) -> Result<Row, Error> {
    Ok(Row {
        name: format!("{}{}", prefix.unwrap_or(""), field.wire_name),
        ty: docs_type(model, &field.ty, struct_name, &field.wire_name),
        default: render_default_cell(struct_name, field)?,
        description: escape_pipes(&flatten_docs(&field.docs)),
    })
}

/// The serde-tag row for a tagged enum: a required discriminator over the
/// variant labels.
fn tag_row(tag: &str, model: &WireModel, enum_name: &str) -> Vec<Row> {
    let some_enum = model.enums.values().find(|e| e.name == enum_name);
    some_enum
        .map(|e| {
            let labels = match &e.kind {
                crate::gen_config::model::WireEnumKind::Tagged { variants, .. } => variants
                    .iter()
                    .map(|v| format!("`\"{}\"`", v.label))
                    .collect::<Vec<_>>()
                    .join(" or "),
                _ => String::new(),
            };
            vec![Row {
                name: tag.to_string(),
                ty: "string".to_string(),
                default: "*required*".to_string(),
                description: format!("{labels}."),
            }]
        })
        .unwrap_or_default()
}

/// The Type-column string for a field's type, with the sidecar's duration
/// overrides applied.
fn docs_type(model: &WireModel, ty: &WireType, struct_name: &str, field: &str) -> String {
    if sidecar::is_duration(struct_name, field) {
        return "duration string".to_string();
    }
    docs_type_inner(model, ty)
}

fn docs_type_inner(model: &WireModel, ty: &WireType) -> String {
    match ty {
        WireType::Option(inner) => docs_type_inner(model, inner),
        WireType::Primitive(name) => name.clone(),
        WireType::Str => "string".to_string(),
        WireType::PathBuf => "path".to_string(),
        WireType::TomlValue => "toml value".to_string(),
        WireType::Vec(inner) => format!("array of {}", docs_type_inner(model, inner)),
        WireType::Map { key, value } => {
            format!(
                "map {} → {}",
                docs_type_inner(model, key),
                docs_type_inner(model, value)
            )
        }
        WireType::Struct(_) => "table".to_string(),
        WireType::Enum(id) => match model.enum_at(*id) {
            Some(e) => match &e.kind {
                crate::gen_config::model::WireEnumKind::Tagged { .. } => "table".to_string(),
                crate::gen_config::model::WireEnumKind::Untagged { variants } => variants
                    .iter()
                    .filter_map(|v| v.payload_type.as_ref())
                    .map(|pt| docs_type_inner(model, pt))
                    .collect::<Vec<_>>()
                    .join(" or "),
            },
            None => "table".to_string(),
        },
        WireType::Toggle(_) => "bool or table".to_string(),
    }
}

/// The Default-column cell for a field, resolved through the sidecar.
fn render_default_cell(struct_name: &str, field: &WireField) -> Result<String, Error> {
    // The validate layer mandates some optional fields.
    if let Some(render) = sidecar::validation_required(struct_name, &field.wire_name) {
        return Ok(render.to_string());
    }
    // The wire itself requires it: not an Option, no serde default.
    if field.required {
        return Ok("*required*".to_string());
    }
    // A serde `default = "<fn>"`.
    if let Some(source) = field
        .attrs
        .default_fn
        .as_deref()
        .and_then(sidecar::serde_fn_default)
    {
        return sidecar::render_default(&DocDefault {
            source,
            inherits_defaults: false,
        })
        .map_err(Error::Sidecar);
    }
    // A validate-layer or engraved default recorded in the sidecar.
    if let Some(dd) = sidecar::validate_default(struct_name, &field.wire_name) {
        return sidecar::render_default(&dd).map_err(Error::Sidecar);
    }
    // A bare `#[serde(default)]` on a non-Option bool is mechanically false.
    if field.attrs.default && !field.ty.is_option() && is_bool(&field.ty) {
        return Ok("`false`".to_string());
    }
    // The residual hole: no recorded default.
    Ok("unset (daemon default)".to_string())
}

fn is_bool(ty: &WireType) -> bool {
    matches!(ty, WireType::Primitive(name) if name == "bool")
}

/// Collapse a doc comment onto one line.
fn flatten_docs(docs: &str) -> String {
    docs.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Escape `|` so a description does not break the markdown table.
fn escape_pipes(s: &str) -> String {
    s.replace('|', "\\|")
}
