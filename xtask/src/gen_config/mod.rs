//! Generate the configuration artifacts from the wire format.
//!
//! One command regenerates both operator-facing artifacts from the parse
//! structs in `crates/config/src/parse/`, read through rustdoc JSON:
//!
//! - `nix/config-options.nix` — the `services.ananke.settings` option tree the
//!   flake's NixOS module consumes.
//! - `docs/configuration.md` — the field-reference tables interleaved with the
//!   hand-written prose fragments.
//!
//! The rustdoc JSON is built with the `rustdoc-json` crate's `Builder` in
//! active-toolchain mode: it runs plain `cargo`, so the flake devShell's
//! rust-overlay nightly is the toolchain and no rustup is required. Outside the
//! shell an active nightly is needed (`cargo +nightly xtask gen-config`).
//!
//! The hand-written residue — validate-layer defaults, duration type hints,
//! section placement — lives in [`sidecar`]. Every sidecar entry is checked
//! against the resolved model before anything is rendered, so a renamed or
//! removed field fails the generator instead of leaving a stale default behind.

mod docs_emit;
mod model;
mod nix_emit;
mod serde_attrs;
mod sidecar;

#[cfg(test)]
mod tests;

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use clap::Args;

use crate::gen_config::docs_emit::ProseFragments;

/// The rustdoc JSON format version this generator targets; see
/// [`model::SUPPORTED_FORMAT_VERSION`].
const FORMAT_VERSION: u32 = model::SUPPORTED_FORMAT_VERSION;

#[derive(Args)]
pub struct GenConfigArgs {
    /// Diff generated output against the committed artifacts; exit non-zero if
    /// different.
    #[arg(long)]
    pub check: bool,
}

pub fn run(args: GenConfigArgs) -> Result<(), Box<dyn std::error::Error>> {
    let repo = repo_root()?;
    let json_path = build_rustdoc_json()?;
    let json = std::fs::read_to_string(&json_path).map_err(|source| {
        format!(
            "failed to read rustdoc JSON at {}: {source}",
            json_path.display()
        )
    })?;
    let model = model_from_json(&json)?;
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

/// Build the rustdoc JSON for `ananke-config` and return its path.
fn build_rustdoc_json() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let manifest = repo_root()?.join("Cargo.toml");
    let path = rustdoc_json::Builder::default()
        .package("ananke-config")
        .manifest_path(manifest)
        .build()
        .map_err(|source| format!("failed to build rustdoc JSON for ananke-config: {source}"))?;
    Ok(path)
}

/// Deserialize the rustdoc JSON, guard its format version, and resolve the
/// wire model.
fn model_from_json(json: &str) -> Result<model::WireModel, Box<dyn std::error::Error>> {
    let krate: rustdoc_types::Crate = serde_json::from_str(json)?;
    if krate.format_version != FORMAT_VERSION {
        return Err(format!(
            "rustdoc JSON format version {} does not match the {} this generator \
             targets; bump the `rustdoc-types` dependency and regenerate",
            krate.format_version, FORMAT_VERSION
        )
        .into());
    }
    Ok(model::build(&krate)?)
}

fn repo_root() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let metadata = cargo_metadata::MetadataCommand::new()
        .no_deps()
        .exec()
        .map_err(|source| format!("failed to read workspace metadata: {source}"))?;
    Ok(metadata.workspace_root.as_std_path().to_path_buf())
}

/// Check every sidecar entry against the resolved model, failing closed on any
/// drift: a stale field path, an unknown serde-default function, a constant
/// that no longer resolves, or a wire struct with no docs section.
fn validate(model: &model::WireModel) -> Result<(), Box<dyn std::error::Error>> {
    // struct name -> the wire names of its fields.
    let mut fields_by_struct: std::collections::BTreeMap<&str, Vec<&str>> =
        std::collections::BTreeMap::new();
    let mut item_names: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for s in model.structs.values() {
        fields_by_struct.insert(
            s.name.as_str(),
            s.fields.iter().map(|f| f.wire_name.as_str()).collect(),
        );
        item_names.insert(s.name.as_str());
    }
    for e in model.enums.values() {
        item_names.insert(e.name.as_str());
    }

    let has_field = |struct_name: &str, field: &str| -> bool {
        fields_by_struct
            .get(struct_name)
            .is_some_and(|fields| fields.contains(&field))
    };

    for (struct_name, field, _) in sidecar::VALIDATION_REQUIRED {
        if !has_field(struct_name, field) {
            return Err(format!(
                "sidecar validation-required entry `{struct_name}.{field}` no longer exists"
            )
            .into());
        }
    }
    for (struct_name, field, default) in sidecar::VALIDATE_DEFAULTS {
        if !has_field(struct_name, field) {
            return Err(format!(
                "sidecar validate-default entry `{struct_name}.{field}` no longer exists"
            )
            .into());
        }
        check_default(&default.source)?;
    }
    for (struct_name, field) in sidecar::DURATION_OVERRIDES {
        if !has_field(struct_name, field) {
            return Err(format!(
                "sidecar duration-override entry `{struct_name}.{field}` no longer exists"
            )
            .into());
        }
    }
    for (_, source) in sidecar::SERDE_FN_DEFAULTS {
        check_default(source)?;
    }
    for (struct_name, _) in sidecar::SECTIONS {
        if !item_names.contains(struct_name) {
            return Err(format!(
                "sidecar section entry `{struct_name}` is not a wire struct or enum"
            )
            .into());
        }
    }
    // Every reachable struct must land in a docs section (or be a declared
    // skip), so a new struct cannot silently vanish from the guide.
    for s in model.structs.values() {
        if sidecar::SECTION_SKIP_STRUCTS.contains(&s.name.as_str()) {
            continue;
        }
        if sidecar::section_of(&s.name).is_none() {
            return Err(format!(
                "wire struct `{}` has no docs section; add it to the sidecar's section table",
                s.name
            )
            .into());
        }
    }
    // Every serde `default = "<fn>"` the wire format uses must have a value.
    for s in model.structs.values() {
        for field in &s.fields {
            if let Some(fn_name) = field.attrs.default_fn.as_deref()
                && sidecar::serde_fn_default(fn_name).is_none()
            {
                return Err(format!(
                    "field `{}.{}` uses serde default fn `{fn_name}`, which the sidecar \
                     does not define a value for",
                    s.name, field.wire_name
                )
                .into());
            }
        }
    }
    Ok(())
}

/// Check that a sidecar default's constant resolves.
fn check_default(default: &sidecar::DefaultSource) -> Result<(), Box<dyn std::error::Error>> {
    match default {
        sidecar::DefaultSource::Literal(_) => Ok(()),
        sidecar::DefaultSource::Const(name) => {
            if sidecar::resolve_const(name).is_some() {
                Ok(())
            } else {
                Err(format!("sidecar default references unknown constant `{name}`").into())
            }
        }
        sidecar::DefaultSource::Duration(name) => {
            if sidecar::resolve_duration_ms(name).is_some() {
                Ok(())
            } else {
                Err(format!("sidecar default references unknown duration constant `{name}`").into())
            }
        }
    }
}
