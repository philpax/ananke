//! Generate the configuration artifacts from the config wire format: the field
//! tables in `docs/configuration.md`, and the `services.ananke.settings` option
//! tree in `nix/config-options.nix`.
//!
//! Both are projections of `<RawConfig as ConfigSchema>::TYPE`, which the
//! parse types in `crates/config/src/parse/` derive.

mod docs;
mod nix;

use std::path::PathBuf;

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
    let guide_path = repo.join("docs/configuration.md");
    let guide = std::fs::read_to_string(&guide_path)
        .map_err(|source| format!("failed to read {}: {source}", guide_path.display()))?;
    let artifacts = [
        (docs::render(&guide, config)?, guide_path),
        (nix::render(config)?, repo.join("nix/config-options.nix")),
    ];

    for (generated, path) in &artifacts {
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

fn repo_root() -> Result<PathBuf, Box<dyn std::error::Error>> {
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
