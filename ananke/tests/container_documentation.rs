//! Hold the pages under `docs/` to the config they document.
//!
//! The generator keeps the field tables honest, but the prose is
//! hand-written: its TOML examples and its operational claims are only as
//! true as the last person to edit them. These tests load every complete
//! example and check that the contract an operator has to know before running
//! a container is actually stated somewhere.

use std::path::Path;

use ananke_config::{EffectiveConfig, parse_toml, resolve_inheritance, validate};

/// The pages about containers, one per kind of documentation.
const CONTAINER_PAGES: [&str; 3] = [
    "how-to/containers.md",
    "reference/containers.md",
    "explanation/containers.md",
];

fn read_page(page: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../docs")
        .join(page);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Every Markdown file below `docs/`, relative to it.
fn all_pages() -> Vec<String> {
    let docs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../docs");
    let mut pages = Vec::new();
    for kind in ["tutorials", "how-to", "reference", "explanation"] {
        for entry in std::fs::read_dir(docs.join(kind)).expect("docs/ has a folder per kind") {
            let name = entry.unwrap().file_name().into_string().unwrap();
            pages.push(format!("{kind}/{name}"));
        }
    }
    pages
}

/// Load `block` the way the daemon does, short of reading any model.
fn load(page: &str, block: &str) -> EffectiveConfig {
    let mut raw = parse_toml(block, Path::new(page))
        .unwrap_or_else(|e| panic!("an example in {page} does not parse: {e}\n{block}"));
    resolve_inheritance(&mut raw)
        .unwrap_or_else(|e| panic!("an example in {page} fails inheritance: {e}\n{block}"));
    validate(&raw).unwrap_or_else(|e| panic!("an example in {page} is invalid: {e}\n{block}"))
}

/// Every fenced ```toml block in `section`.
fn toml_blocks(section: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut rest = section;
    while let Some(open) = rest.find("```toml\n") {
        rest = &rest[open + "```toml\n".len()..];
        let close = rest.find("```").expect("unterminated toml fence");
        blocks.push(rest[..close].to_string());
        rest = &rest[close + 3..];
    }
    blocks
}

#[test]
fn container_documentation_examples_parse() {
    let examples: Vec<_> = CONTAINER_PAGES
        .iter()
        .flat_map(|page| {
            toml_blocks(&read_page(page))
                .into_iter()
                .map(move |b| (page, b))
        })
        .collect();
    assert!(
        examples.len() >= 3,
        "expected the container docs to carry the llama.cpp, vLLM, and no-entrypoint examples; found {}",
        examples.len()
    );

    for (i, (page, block)) in examples.iter().enumerate() {
        // Each example is a container service, or the docs are illustrating
        // something other than what the page is for.
        for svc in &load(page, block).services {
            assert!(
                svc.container.is_some(),
                "container example {i} declares service `{}` with no [service.container] block",
                svc.name
            );
        }
    }
}

#[test]
fn every_complete_example_loads() {
    let mut loaded = 0;
    for page in all_pages() {
        for block in toml_blocks(&read_page(&page)) {
            // The rest are fragments of a service: a sub-table, or bare keys.
            let first = block.trim_start();
            if first.starts_with('[') && !first.starts_with("[service.") {
                load(&page, &block);
                loaded += 1;
            }
        }
    }
    assert!(loaded > 0, "found no examples");
}

#[test]
fn container_documentation_covers_operational_contract() {
    let section = CONTAINER_PAGES.map(read_page).join("\n");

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
