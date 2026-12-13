//! Render `docs/configuration.md` from the wire model and the hand-written
//! prose fragments.
//!
//! The document is built as a block AST — headings, prose fragments, and
//! generated field tables — and rendered with exactly one blank line after
//! each block, so the spacing is structural rather than a sequence of
//! hand-managed `writeln!` calls. The section order and prose placement
//! mirror the guide's established structure; only the field tables are
//! generated, from the parse structs via the wire model. Defaults, duration
//! type hints, and required-ness come from the `#[config_schema(...)]`
//! metadata on the parse types, projected into specs — there is no second
//! table to drift.

use std::{collections::BTreeMap, fmt::Write as _};

use crate::gen_config::model::{WireField, WireModel, WireStruct, WireType};

/// The hand-written prose fragments, interleaved with the generated tables.
pub struct ProseFragments {
    pub overview: String,
    pub daemon: String,
    pub openai_api: String,
    pub defaults: String,
    pub devices: String,
    pub service_common: String,
    pub service_lifecycle: String,
    pub service_placement: String,
    pub health: String,
    pub resource_allocation: String,
    pub filters: String,
    pub metadata: String,
    pub tracking: String,
    pub auto_restart: String,
    pub auto_restart_error_rate: String,
    pub auto_restart_periodic: String,
    pub auto_restart_ttft_stall: String,
    pub auto_restart_generation_stall: String,
    pub auto_restart_spec_collapse: String,
    pub auto_restart_footer: String,
    pub llama_cpp: String,
    pub llama_cpp_runtime: String,
    pub estimation: String,
    pub sampling: String,
    pub command: String,
    pub openai_proxy: String,
    pub container: String,
    pub inheritance: String,
}

#[derive(Debug)]
pub enum Error {
    MissingStruct(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingStruct(name) => write!(f, "wire struct `{name}` is not in the model"),
        }
    }
}

impl std::error::Error for Error {}

/// Build the guide: the prose fragments in their fixed order, each followed
/// by the field table generated from its wire struct.
pub fn render(model: &WireModel, prose: &ProseFragments) -> Result<String, Error> {
    let index = build_index(model);
    let mut doc = Document::new();

    doc.prose(&prose.overview);
    doc.section(
        2,
        "Daemon Settings",
        &prose.daemon,
        table(&index, model, "DaemonConfig")?,
    );
    doc.section(
        2,
        "OpenAI API Settings",
        &prose.openai_api,
        table(&index, model, "OpenAiApiConfig")?,
    );

    doc.heading(2, "Global Defaults");
    doc.prose(&prose.defaults);
    doc.table(table(&index, model, "DefaultsConfig")?);

    // The devices section carries the DevicesConfig table plus the nested
    // CpuConfig block's fields under a `cpu.` prefix.
    doc.heading(2, "Device Configuration");
    doc.prose(&prose.devices);
    let mut devices_rows = table_filtered(&index, model, "DevicesConfig", &["cpu"])?;
    devices_rows.extend(table_with_prefix(&index, model, "CpuConfig", "cpu.")?);
    doc.table(devices_rows);

    // Service configuration: the common fields plus the `template` tag, then
    // the lifecycle and placement prose and their tables.
    doc.heading(2, "Service Configuration");
    doc.prose(&prose.service_common);
    let mut common_rows = table(&index, model, "RawServiceCommon")?;
    common_rows.splice(0..0, tag_row("template", model, "RawService"));
    doc.table(common_rows);
    doc.prose(&prose.service_lifecycle);
    doc.table(table(&index, model, "RawServiceDevices")?);
    doc.prose(&prose.service_placement);

    doc.subsection(
        "Health Checks",
        &prose.health,
        table(&index, model, "RawHealth")?,
    );
    doc.subsection(
        "Resource Allocation",
        &prose.resource_allocation,
        table(&index, model, "RawAllocation")?,
    );
    doc.subsection(
        "Request Filters",
        &prose.filters,
        table(&index, model, "RawFilters")?,
    );

    doc.heading(3, "Metadata");
    doc.prose(&prose.metadata);

    doc.subsection(
        "Tracking",
        &prose.tracking,
        table(&index, model, "RawTracking")?,
    );

    // Auto-restart: the policy table, then each trigger's prose and sub-table.
    doc.subsection(
        "Auto-restart",
        &prose.auto_restart,
        table(&index, model, "RawAutoRestart")?,
    );
    doc.prose(&prose.auto_restart_error_rate);
    doc.table(table(&index, model, "RawErrorRateSettings")?);
    doc.prose(&prose.auto_restart_periodic);
    doc.table(table(&index, model, "RawPeriodicSettings")?);
    doc.prose(&prose.auto_restart_ttft_stall);
    doc.table(table(&index, model, "RawTtftStallSettings")?);
    doc.prose(&prose.auto_restart_generation_stall);
    doc.table(table(&index, model, "RawGenerationStallSettings")?);
    doc.prose(&prose.auto_restart_spec_collapse);
    doc.table(table(&index, model, "RawSpecCollapseSettings")?);
    doc.prose(&prose.auto_restart_footer);

    doc.heading(2, "Templates");
    doc.heading(3, "llama-cpp");
    doc.prose(&prose.llama_cpp);
    doc.table(table(&index, model, "RawLlamaCppService")?);

    // The `runtime` table: the `kind` discriminator plus the ik-llama knobs.
    doc.heading(4, "Serving Runtime");
    doc.prose(&prose.llama_cpp_runtime);
    let mut runtime_rows = tag_row("kind", model, "RawRuntime");
    runtime_rows.extend(table(&index, model, "RawIkSettings")?);
    doc.table(runtime_rows);

    doc.heading(4, "Estimation Overrides");
    doc.prose(&prose.estimation);
    doc.table(table(&index, model, "EstimationConfig")?);

    doc.heading(4, "Sampling");
    doc.prose(&prose.sampling);
    doc.table(table(&index, model, "SamplingConfig")?);

    doc.heading(3, "command");
    doc.prose(&prose.command);
    doc.table(table(&index, model, "RawCommandService")?);
    doc.subsection(
        "OpenAI Proxy",
        &prose.openai_proxy,
        table(&index, model, "RawOpenAiProxy")?,
    );

    doc.heading(2, "Container Workloads");
    doc.prose(&prose.container);
    doc.table(table(&index, model, "RawContainerConfig")?);
    doc.subsection("Mounts", "", table(&index, model, "RawContainerMount")?);
    doc.subsection(
        "Extra publications",
        "",
        table(&index, model, "RawPortPublication")?,
    );

    doc.heading(2, "Service Inheritance");
    doc.prose(&prose.inheritance);

    Ok(doc.to_markdown())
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
    let rows = table_rows(&index, model, struct_name, prefix, &[])?;
    let mut out = String::new();
    write_table(&mut out, &rows);
    Ok(out)
}

// ── document AST ───────────────────────────────────────────────────────

/// One block of the generated guide.
enum Block {
    /// A heading, rendered as `level` hash marks plus the title.
    Heading(u8, String),
    /// A hand-written prose fragment, rendered verbatim.
    Prose(String),
    /// A generated field table.
    Table(Vec<Row>),
}

impl Block {
    /// Write the block's content, without the trailing blank line.
    fn write_to(&self, out: &mut String) {
        match self {
            Self::Heading(level, title) => {
                writeln!(out, "{} {title}", "#".repeat(usize::from(*level))).unwrap();
            }
            Self::Prose(fragment) => {
                writeln!(out, "{}", fragment.trim_end()).unwrap();
            }
            Self::Table(rows) => write_table(out, rows),
        }
    }
}

/// The generated guide: an ordered list of blocks. The renderer puts exactly
/// one blank line after each block, which is the guide's spacing contract;
/// no block can produce a blank line of its own, so the result never carries
/// a run of three newlines.
struct Document {
    blocks: Vec<Block>,
}

impl Document {
    fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    fn heading(&mut self, level: u8, title: &str) {
        self.blocks.push(Block::Heading(level, title.to_string()));
    }

    /// An empty fragment contributes no block.
    fn prose(&mut self, fragment: &str) {
        if !fragment.is_empty() {
            self.blocks.push(Block::Prose(fragment.to_string()));
        }
    }

    fn table(&mut self, rows: Vec<Row>) {
        self.blocks.push(Block::Table(rows));
    }

    /// A heading, its prose, and its field table: the shape most sections
    /// have.
    fn section(&mut self, level: u8, title: &str, prose: &str, rows: Vec<Row>) {
        self.heading(level, title);
        self.prose(prose);
        self.table(rows);
    }

    fn subsection(&mut self, title: &str, prose: &str, rows: Vec<Row>) {
        self.section(3, title, prose, rows);
    }

    fn to_markdown(&self) -> String {
        let mut out = String::with_capacity(64 * 1024);
        for block in &self.blocks {
            block.write_to(&mut out);
            out.push('\n');
        }
        out
    }
}

/// One rendered table row.
struct Row {
    name: String,
    ty: String,
    default: String,
    description: String,
}

fn write_table(out: &mut String, rows: &[Row]) {
    writeln!(out, "| Field | Type | Default | Description |").unwrap();
    writeln!(out, "| --- | --- | --- | --- |").unwrap();
    for row in rows {
        writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            row.name, row.ty, row.default, row.description
        )
        .unwrap();
    }
}

// ── row construction ───────────────────────────────────────────────────

type Index<'a> = BTreeMap<&'a str, &'a WireStruct>;

fn build_index(model: &WireModel) -> Index<'_> {
    model
        .structs_by_name
        .values()
        .map(|s| (s.name.as_str(), s))
        .collect()
}

/// The rows for a struct's fields, skipping flattened fields (they are not
/// TOML keys of their own).
fn table(index: &Index<'_>, model: &WireModel, struct_name: &str) -> Result<Vec<Row>, Error> {
    table_rows(index, model, struct_name, None, &[])
}

fn table_filtered(
    index: &Index<'_>,
    model: &WireModel,
    struct_name: &str,
    exclude: &[&str],
) -> Result<Vec<Row>, Error> {
    table_rows(index, model, struct_name, None, exclude)
}

/// The rows for a struct folded into another's section, each field name
/// carrying `prefix`.
fn table_with_prefix(
    index: &Index<'_>,
    model: &WireModel,
    struct_name: &str,
    prefix: &str,
) -> Result<Vec<Row>, Error> {
    table_rows(index, model, struct_name, Some(prefix), &[])
}

fn table_rows(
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

fn row_for(
    model: &WireModel,
    _struct_name: &str,
    prefix: Option<&str>,
    field: &WireField,
) -> Result<Row, Error> {
    Ok(Row {
        name: format!("{}{}", prefix.unwrap_or(""), field.wire_name),
        ty: docs_type(model, field),
        default: render_default_cell(model, field)?,
        description: escape_pipes(&flatten_docs(&field.docs)),
    })
}

/// The serde-tag row for a tagged enum: a required discriminator over the
/// variant labels.
fn tag_row(tag: &str, model: &WireModel, enum_name: &str) -> Vec<Row> {
    let some_enum = model.enums_by_name.values().find(|e| e.name == enum_name);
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

// ── cell rendering ─────────────────────────────────────────────────────

/// The Type-column string for a field's type, with the spec's duration
/// marker applied.
fn docs_type(model: &WireModel, field: &WireField) -> String {
    if field.duration {
        return "duration string".to_string();
    }
    docs_type_inner(model, &field.ty)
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
        WireType::Enum(name) => match model.enum_at(name) {
            Some(e) => match &e.kind {
                crate::gen_config::model::WireEnumKind::Tagged { .. } => "table".to_string(),
                crate::gen_config::model::WireEnumKind::Plain { .. } => "string".to_string(),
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

/// The Default-column cell for a field: the spec cell when one applies,
/// then the mechanical residuals the wire format decides alone.
fn render_default_cell(model: &WireModel, field: &WireField) -> Result<String, Error> {
    // The spec decides: validate-required, wire-required, serde-fn, typed,
    // and doc defaults, with the inherits-defaults suffix applied.
    if let Some(cell) = &field.default_cell {
        return Ok(cell.clone());
    }
    // The wire itself requires it (the spec walker records this cell too;
    // this arm keeps hand-built test models honest).
    if field.required {
        return Ok("*required*".to_string());
    }
    // A bare `#[serde(default)]` on a non-Option bool is mechanically false.
    if field.attrs.default && !field.ty.is_option() && is_bool(&field.ty) {
        return Ok("`false`".to_string());
    }
    // An unset plain enum falls back to its `#[default]` variant, quoted like
    // any enum-string default.
    let inner = match &field.ty {
        WireType::Option(inner) => inner.as_ref(),
        other => other,
    };
    if let WireType::Enum(name) = inner
        && let Some(enum_model) = model.enum_at(name)
        && let crate::gen_config::model::WireEnumKind::Plain { default_label, .. } =
            &enum_model.kind
        && let Some(label) = default_label
    {
        return Ok(format!("`\"{label}\"`"));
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
