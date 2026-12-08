//! Workspace automation for ananke.
//!
//! Invoked via the `xtask` cargo alias from the workspace root, e.g.
//! `cargo xtask release 0.2.0`. Keep new subcommands narrow and prefer
//! shell-outs to git/cargo over re-implementing their behaviour.

use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod gen_api_docs;
mod gen_api_types;
mod gen_config;
mod gen_config_docs;
mod release;
mod subset_fonts;

#[derive(Parser)]
#[command(name = "xtask", about = "ananke workspace automation")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Bump the workspace version, commit the change, and create a v-tag locally.
    Release(release::Args),
    /// Generate `docs/api.md` from the OpenAPI spec.
    GenApiDocs(gen_api_docs::GenApiDocsArgs),
    /// Generate `frontend/src/api/types.ts` from the OpenAPI spec.
    GenApiTypes(gen_api_types::GenApiTypesArgs),
    /// Generate `docs/configuration.md` and `nix/config-options.nix` from the
    /// config wire format.
    GenConfig(gen_config::GenConfigArgs),
    /// Generate `docs/configuration.md` from the descriptor table.
    GenConfigDocs(gen_config_docs::GenConfigDocsArgs),
    /// Regenerate the frontend's Iosevka web fonts from the pinned release.
    SubsetFonts(subset_fonts::SubsetFontsArgs),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        Command::Release(args) => release::run(args).map_err(Into::into),
        Command::GenApiDocs(args) => gen_api_docs::run(args).map_err(Into::into),
        Command::GenApiTypes(args) => gen_api_types::run(args).map_err(Into::into),
        Command::GenConfig(args) => gen_config::run(args),
        Command::GenConfigDocs(args) => gen_config_docs::run(args).map_err(Into::into),
        Command::SubsetFonts(args) => subset_fonts::run(args).map_err(Into::into),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(1)
        }
    }
}
