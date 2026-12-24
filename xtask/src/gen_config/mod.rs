//! Generate the configuration artifacts from the config wire format: the field
//! tables in the pages under `docs/`, and the `services.ananke.settings` option
//! tree in `nix/config-options.nix`.
//!
//! Both are projections of `<RawConfig as ConfigSchema>::TYPE`, which the
//! parse types in `crates/config/src/parse/` derive.

mod docs;
mod nix;

use std::path::{Path, PathBuf};

use ananke_config::parse::RawConfig;
use ananke_config_schema::ConfigSchema;
use clap::Args;

#[derive(Args)]
pub struct GenConfigArgs {
    /// Diff generated output against the committed artifacts; exit non-zero if
    /// different.
    #[arg(long)]
    pub check: bool,
}

pub fn run(args: GenConfigArgs) -> Result<(), Box<dyn std::error::Error>> {
    let repo = repo_root()?;
    let config = RawConfig::TYPE.expect_struct();
    let mut pages = Vec::new();
    read_pages(&repo.join("docs"), &mut pages)?;
    let mut artifacts = docs::render(pages, config)?;
    artifacts.push((repo.join("nix/config-options.nix"), nix::render(config)?));

    for (path, generated) in &artifacts {
        if !args.check {
            std::fs::write(path, generated)
                .map_err(|source| format!("failed to write {}: {source}", path.display()))?;
            println!("wrote {}", path.display());
        } else if std::fs::read_to_string(path).ok().as_ref() != Some(generated) {
            return Err(
                format!("{} is stale; run `cargo xtask gen-config`", path.display()).into(),
            );
        }
    }
    Ok(())
}

/// Read every Markdown file below `dir`.
fn read_pages(dir: &Path, pages: &mut Vec<docs::Page>) -> Result<(), String> {
    let read_error = |path: &Path, source| format!("failed to read {}: {source}", path.display());
    let entries = std::fs::read_dir(dir).map_err(|source| read_error(dir, source))?;
    for entry in entries {
        let path = entry.map_err(|source| read_error(dir, source))?.path();
        if path.is_dir() {
            read_pages(&path, pages)?;
        } else if path.extension().is_some_and(|extension| extension == "md") {
            let text =
                std::fs::read_to_string(&path).map_err(|source| read_error(&path, source))?;
            pages.push((path, text));
        }
    }
    Ok(())
}

pub fn repo_root() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let metadata = cargo_metadata::MetadataCommand::new()
        .no_deps()
        .exec()
        .map_err(|source| format!("failed to read workspace metadata: {source}"))?;
    Ok(metadata.workspace_root.into_std_path_buf())
}

/// Collapse a doc comment onto one line.
fn one_line(docs: &str) -> String {
    docs.split_whitespace().collect::<Vec<_>>().join(" ")
}
