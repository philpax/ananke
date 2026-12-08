//! Hold `docs/configuration.md`'s container section to the config it
//! documents.
//!
//! The generator keeps the field tables honest, but the prose fragment is
//! hand-written: its TOML examples and its operational claims are only as
//! true as the last person to edit them. These tests parse every example
//! and check that the contract an operator has to know before running a
//! container is actually stated somewhere.

use std::path::Path;

use ananke_config::{parse_toml, resolve_inheritance, validate};
use comrak::{
    Arena, Options,
    nodes::{LineColumn, NodeValue},
    parse_document,
};

/// GFM tables, the one extension the generated docs use.
fn markdown_options() -> Options<'static> {
    let mut options = Options::default();
    options.extension.table = true;
    options
}

/// Convert a 1-based line/column source position into a byte offset into `doc`.
fn byte_offset(doc: &str, position: LineColumn) -> usize {
    let mut offset = 0;
    for (index, line) in doc.split_inclusive('\n').enumerate() {
        if index + 1 == position.line {
            let body = line.trim_end_matches(['\n', '\r']);
            return offset + (position.column - 1).min(body.len());
        }
        offset += line.len();
    }
    doc.len()
}

/// The concatenated inline text of a node's children: plain text and code
/// spans, which is all a heading's label is made of.
fn inline_text(node: comrak::Node<'_>, out: &mut String) {
    match &node.data.borrow().value {
        NodeValue::Text(text) => out.push_str(text),
        NodeValue::Code(code) => out.push_str(&code.literal),
        _ => {
            for child in node.children() {
                inline_text(child, out);
            }
        }
    }
}

/// The container section of the generated configuration reference: from the
/// `## Container Workloads` heading up to the next level-2 heading. The slice
/// is located through the parsed heading structure, so a `## ` line inside a
/// code block cannot truncate it.
fn container_section() -> String {
    let doc = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs/configuration.md"),
    )
    .expect("docs/configuration.md must exist");

    let arena = Arena::new();
    let root = parse_document(&arena, &doc, &markdown_options());
    let mut start = None;
    let mut end = doc.len();
    for node in root.children() {
        if !matches!(&node.data.borrow().value, NodeValue::Heading(heading) if heading.level == 2) {
            continue;
        }
        let mut label = String::new();
        for child in node.children() {
            inline_text(child, &mut label);
        }
        if label == "Container Workloads" {
            start = Some(byte_offset(&doc, node.data.borrow().sourcepos.start));
        } else if start.is_some() {
            end = byte_offset(&doc, node.data.borrow().sourcepos.start);
            break;
        }
    }
    let begin = start.expect("configuration.md must document container workloads");
    doc[begin..end].to_string()
}

/// Every fenced ```toml block in `section`.
fn toml_blocks(section: &str) -> Vec<String> {
    let arena = Arena::new();
    let root = parse_document(&arena, section, &markdown_options());
    let mut blocks = Vec::new();
    for node in root.descendants() {
        if let NodeValue::CodeBlock(block) = &node.data.borrow().value
            && block.fenced
            && block.info.trim() == "toml"
        {
            blocks.push(block.literal.clone());
        }
    }
    blocks
}

/// Field names declared in the markdown table rows of `section`. The generator
/// renders each field as a backticked first cell of a body row; header rows
/// carry no field.
fn table_field_names(section: &str) -> Vec<String> {
    let arena = Arena::new();
    let root = parse_document(&arena, section, &markdown_options());
    let mut names = Vec::new();
    for node in root.descendants() {
        if !matches!(&node.data.borrow().value, NodeValue::TableRow(row) if !row.header) {
            continue;
        }
        if let Some(cell) = node.children().next() {
            let mut name = String::new();
            inline_text(cell, &mut name);
            names.push(name);
        }
    }
    names
}

#[test]
fn container_documentation_examples_parse() {
    let blocks = toml_blocks(&container_section());
    assert!(
        blocks.len() >= 3,
        "expected the container docs to carry the llama.cpp, command, and overview examples; found {}",
        blocks.len()
    );

    for (i, block) in blocks.iter().enumerate() {
        let mut raw = parse_toml(block, Path::new("/docs/configuration.md"))
            .unwrap_or_else(|e| panic!("container example {i} does not parse: {e}\n{block}"));
        resolve_inheritance(&mut raw)
            .unwrap_or_else(|e| panic!("container example {i} fails inheritance: {e}"));
        let effective = validate(&raw)
            .unwrap_or_else(|e| panic!("container example {i} fails validation: {e}\n{block}"));

        // Each example is a container service, or the docs are illustrating
        // something other than what the section is for.
        for svc in &effective.services {
            assert!(
                svc.container.is_some(),
                "container example {i} declares service `{}` with no [service.container] block",
                svc.name
            );
        }
    }
}

#[test]
fn container_documentation_covers_operational_contract() {
    let section = container_section();

    // Every field the generated container tables declare must be reachable
    // from this section. The field list is parsed from the generated tables
    // themselves, so this guards the table format and catches a generator
    // that stops rendering the container fields.
    let declared = table_field_names(&section);
    assert!(
        !declared.is_empty(),
        "container docs declare no fields; the generated tables did not render"
    );
    for name in &declared {
        assert!(
            section.contains(&format!("`{name}`")),
            "container docs never mention the `{name}` field"
        );
    }

    // The operational topics an operator has to know before running one.
    for (topic, needle) in [
        ("image prerequisites", "neither pulls nor builds"),
        ("runtime selection", "podman"),
        ("environment allowlisting", "env_passthrough"),
        ("secret handling", "never leave the runtime invocation"),
        ("host networking", "network = \"host\""),
        ("loopback-only publication", "127.0.0.1:<private_port>"),
        ("mount path translation", "chat_template_file"),
        ("opaque paths", "extra_args"),
        ("CDI GPU injection", "nvidia.com/gpu=${id}"),
        ("cgroup attribution", "cgroup"),
        ("detached lifecycle", "logs --follow"),
        ("explicit cleanup", "`--rm` is deliberately not used"),
        ("restart reconciliation", "owner UUID"),
        ("shutdown sweep", "overruns `shutdown_timeout`"),
        ("uncatchable signals", "SIGKILL"),
        ("combined log stream", "`combined`"),
    ] {
        assert!(
            section.contains(needle),
            "container docs do not cover {topic} (looked for {needle:?})"
        );
    }
}
