{ pkgs }:

let
  inherit (pkgs) lib;
  inherit (lib.importTOML ../Cargo.toml) workspace;
  inherit (workspace.package) version;

  toolchain = pkgs.rust-bin.stable.latest.minimal;
  rustPlatform = pkgs.makeRustPlatform {
    cargo = toolchain;
    rustc = toolchain;
  };

  # The lockfiles carry every hash the two builds need, so a dependency or
  # version bump has nothing to update here.
  frontend = pkgs.buildNpmPackage {
    pname = "ananke-frontend";
    inherit version;
    src = ../frontend;
    nodejs = pkgs.nodejs_24;
    npmDeps = pkgs.importNpmLock { npmRoot = ../frontend; };
    npmConfigHook = pkgs.importNpmLock.npmConfigHook;
    # Matches ananke/build.rs and the release workflow.
    npmFlags = [ "--legacy-peer-deps" ];
    installPhase = "cp -r dist $out";
  };

  ananke = rustPlatform.buildRustPackage {
    pname = "ananke";
    inherit version;
    src = ../.;
    cargoLock.lockFile = ../Cargo.lock;
    cargoBuildFlags = [ "-p" "ananke" "-p" "anankectl" ];

    # ananke/build.rs runs npm, which the sandbox has no network for.
    env.ANANKE_SKIP_FRONTEND_BUILD = "1";
    preBuild = "cp -r ${frontend} frontend/dist";
    # The workspace builds SQLite from source, and the sandbox has no other.
    dontCargoUseSystemLibs = true;
    # CI runs the tests.
    doCheck = false;

    meta = {
      description = "A GPU/CPU-aware model proxy daemon for LLMs and other AI tools";
      homepage = "https://github.com/philpax/ananke";
      license = lib.licenses.mit;
      mainProgram = "ananke";
      platforms = lib.platforms.linux;
    };
  };
in
{
  default = ananke;
  # For `nix run .#anankectl`: a package has one main program, and the daemon
  # is this one's.
  anankectl = pkgs.writeShellScriptBin "anankectl" ''
    exec ${ananke}/bin/anankectl "$@"
  '';
}
