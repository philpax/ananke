//! Generate the configuration artifacts from the wire format.
//!
//! One command regenerates both operator-facing artifacts from the parse
//! structs in `crates/config/src/parse/`, projected at compile time by the
//! `ConfigSchema` derive into specs the walker consumes:
//!
//! - `nix/config-options.nix` — the `services.ananke.settings` option tree the
//!   flake's NixOS module consumes.
//! - `docs/configuration.md` — the field-reference tables interleaved with the
//!   hand-written prose fragments.
//!
//! The generator runs on a stable toolchain: the derive and const-eval are
//! stable, and no nightly rustdoc is involved.
//!
//! The `#[config_schema(...)]` metadata on the parse types — defaults,
//! duration type hints, required-ness — is the single source of truth,
//! projected at compile time by the `ConfigSchema` derive. Section
//! placement (`structure`) is the remaining hand-written residue; every
//! reachable type must land in a section or be a declared skip, so a new
//! type cannot silently vanish from the guide.

mod docs_emit;
mod model;
mod nix_emit;
mod spec_walk;
mod structure;

#[cfg(test)]
mod tests;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use clap::Args;

use crate::gen_config::docs_emit::ProseFragments;

#[derive(Args)]
pub struct GenConfigArgs {
    /// Diff generated output against the committed artifacts; exit non-zero if
    /// different.
    #[arg(long)]
    pub check: bool,
}

pub fn run(args: GenConfigArgs) -> Result<(), Box<dyn std::error::Error>> {
    let repo = repo_root()?;
    let model = model_from_specs()?;
    validate(&model)?;

    let nix = nix_emit::render(&model)?;
    let docs = docs_emit::render(&model, &load_prose(&repo)?)?;
    let artifacts = [
        (repo.join("nix").join("config-options.nix"), nix),
        (repo.join("docs").join("configuration.md"), docs),
    ];

    if args.check {
        let mut stale = false;
        for (path, generated) in &artifacts {
            match std::fs::read_to_string(path) {
                Ok(existing) if &existing == generated => {}
                Ok(_) => {
                    eprintln!("{} is stale; run `cargo xtask gen-config`", path.display());
                    stale = true;
                }
                Err(source) => {
                    eprintln!("failed to read {}: {source}", path.display());
                    stale = true;
                }
            }
        }
        if stale {
            return Err("generated artifacts are stale".into());
        }
        println!("generated artifacts are up to date");
        return Ok(());
    }

    for (path, generated) in &artifacts {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, generated)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

/// The prose directory, relative to the workspace root.
const PROSE_DIR: &str = "xtask/src/gen_config/prose";

/// Load the hand-written prose fragments from the prose directory. The guide
/// references each fragment by file stem; every referenced fragment must
/// exist, and every file in the directory must be referenced, so a missing or
/// orphaned fragment fails the run. The serving-runtime fragment is optional:
/// that section carries no prose of its own; its table speaks for itself.
fn load_prose(repo: &Path) -> Result<ProseFragments, Box<dyn std::error::Error>> {
    let dir = repo.join(PROSE_DIR);
    let mut fragments: BTreeMap<String, String> = BTreeMap::new();
    let entries = std::fs::read_dir(&dir)
        .map_err(|source| format!("failed to read prose directory {}: {source}", dir.display()))?;
    for entry in entries {
        let path = entry?.path();
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| format!("prose entry has no usable name: {}", path.display()))?
            .to_string();
        let contents = std::fs::read_to_string(&path).map_err(|source| {
            format!("failed to read prose fragment {}: {source}", path.display())
        })?;
        fragments.insert(stem, contents);
    }

    let llama_cpp_runtime = fragments.remove("llama_cpp_runtime").unwrap_or_default();
    let mut take = |name: &str| -> Result<String, Box<dyn std::error::Error>> {
        fragments.remove(name).ok_or_else(|| {
            format!("missing prose fragment `{name}.md` in {}", dir.display()).into()
        })
    };

    let prose = ProseFragments {
        overview: take("overview")?,
        daemon: take("daemon")?,
        openai_api: take("openai_api")?,
        defaults: take("defaults")?,
        devices: take("devices")?,
        service_common: take("service_common")?,
        service_lifecycle: take("service_lifecycle")?,
        service_placement: take("service_placement")?,
        health: take("health")?,
        resource_allocation: take("resource_allocation")?,
        filters: take("filters")?,
        metadata: take("metadata")?,
        tracking: take("tracking")?,
        auto_restart: take("auto_restart")?,
        auto_restart_error_rate: take("auto_restart_error_rate")?,
        auto_restart_periodic: take("auto_restart_periodic")?,
        auto_restart_ttft_stall: take("auto_restart_ttft_stall")?,
        auto_restart_generation_stall: take("auto_restart_generation_stall")?,
        auto_restart_spec_collapse: take("auto_restart_spec_collapse")?,
        auto_restart_footer: take("auto_restart_footer")?,
        llama_cpp: take("llama_cpp")?,
        llama_cpp_runtime,
        estimation: take("estimation")?,
        sampling: take("sampling")?,
        command: take("command")?,
        openai_proxy: take("openai_proxy")?,
        container: take("container")?,
        inheritance: take("inheritance")?,
    };

    if !fragments.is_empty() {
        let orphans = fragments.keys().cloned().collect::<Vec<_>>().join(", ");
        return Err(format!(
            "unreferenced prose fragment(s) in {}: {orphans}",
            dir.display()
        )
        .into());
    }
    Ok(prose)
}

/// Every item in every per-module `SCHEMA_TYPES` registry, collected for
/// the spec walker and the registry checks.
pub(crate) fn all_schema_refs() -> Vec<ananke_config_schema::ConfigSpecRef> {
    let mut out = Vec::new();
    out.extend(
        ananke_config::parse::AUTO_RESTART_SCHEMA_TYPES
            .iter()
            .copied(),
    );
    out.extend(ananke_config::parse::COMMAND_SCHEMA_TYPES.iter().copied());
    out.extend(ananke_config::parse::COMMON_SCHEMA_TYPES.iter().copied());
    out.extend(ananke_config::parse::CONTAINER_SCHEMA_TYPES.iter().copied());
    out.extend(ananke_config::parse::LLAMA_CPP_SCHEMA_TYPES.iter().copied());
    out.extend(ananke_config::parse::SERVICE_SCHEMA_TYPES.iter().copied());
    out.extend(ananke_config::parse::TOP_LEVEL_SCHEMA_TYPES.iter().copied());
    out
}

/// Build the wire model from the compile-time specs.
pub(crate) fn model_from_specs() -> Result<model::WireModel, Box<dyn std::error::Error>> {
    let refs = all_schema_refs();
    Ok(spec_walk::build_from_specs(&refs)?)
}

fn repo_root() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let metadata = cargo_metadata::MetadataCommand::new()
        .no_deps()
        .exec()
        .map_err(|source| format!("failed to read workspace metadata: {source}"))?;
    Ok(metadata.workspace_root.as_std_path().to_path_buf())
}

/// Check section coverage against the resolved model, failing closed on any
/// drift: a section entry naming a type that no longer exists, or a reachable
/// type with no docs section.
fn validate(model: &model::WireModel) -> Result<(), Box<dyn std::error::Error>> {
    // Every item (struct or enum) must land in a docs section or be a
    // declared skip, so a new type cannot silently vanish from the guide.
    let mut item_names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for s in model.structs_by_name.values() {
        item_names.insert(s.name.as_str());
    }
    for e in model.enums_by_name.values() {
        item_names.insert(e.name.as_str());
    }
    for (struct_name, _) in structure::SECTIONS {
        if !item_names.contains(struct_name) {
            return Err(
                format!("section entry `{struct_name}` is not a wire struct or enum").into(),
            );
        }
    }
    for s in model.structs_by_name.values() {
        if structure::SECTION_SKIP_STRUCTS.contains(&s.name.as_str()) {
            continue;
        }
        if structure::section_of(&s.name).is_none() {
            return Err(format!(
                "wire struct `{}` has no docs section; add it to the section table",
                s.name
            )
            .into());
        }
    }
    // Every reachable enum must also land in a section or be a skip: the
    // tagged-service enum is the declared skip; `RawRuntime` is sectioned.
    for e in model.enums_by_name.values() {
        if structure::SECTION_SKIP_STRUCTS.contains(&e.name.as_str()) {
            continue;
        }
        if structure::section_of(&e.name).is_none() {
            return Err(format!(
                "wire enum `{}` has no docs section; add it to the section table",
                e.name
            )
            .into());
        }
    }
    Ok(())
}
