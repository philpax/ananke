//! Workspace automation for ananke.
//!
//! Invoked via the `xtask` cargo alias from the workspace root, e.g.
//! `cargo xtask release 0.2.0`. Keep new subcommands narrow and prefer
//! shell-outs to git/cargo over re-implementing their behaviour.

use std::process::ExitCode;

use clap::{Parser, Subcommand};

mod gen_api_docs;
mod gen_api_types;
mod gen_cli_docs;
mod gen_config;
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
    /// Generate `docs/reference/api.md` from the OpenAPI spec.
    GenApiDocs(gen_api_docs::GenApiDocsArgs),
    /// Generate `frontend/src/api/types.ts` from the OpenAPI spec.
    GenApiTypes(gen_api_types::GenApiTypesArgs),
    /// Generate `docs/reference/anankectl.md` from the CLI's definition.
    GenCliDocs(gen_cli_docs::GenCliDocsArgs),
    /// Generate the config field tables under `docs/` and
    /// `nix/config-options.nix` from the config wire format.
    GenConfig(gen_config::GenConfigArgs),
    /// Regenerate the frontend's Iosevka web fonts from the pinned release.
    SubsetFonts(subset_fonts::SubsetFontsArgs),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result: Result<(), Box<dyn std::error::Error>> = match cli.command {
        Command::Release(args) => release::run(args).map_err(Into::into),
        Command::GenApiDocs(args) => gen_api_docs::run(args).map_err(Into::into),
        Command::GenApiTypes(args) => gen_api_types::run(args).map_err(Into::into),
        Command::GenCliDocs(args) => gen_cli_docs::run(args),
        Command::GenConfig(args) => gen_config::run(args),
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
