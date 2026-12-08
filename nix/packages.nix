# The ananke package: daemon + CLI in one derivation.
#
# The frontend is built out-of-band and dropped into `frontend/dist` before
# the Rust build: `ananke/build.rs` normally shells out to npm, which the
# sandbox forbids, so we set `ANANKE_SKIP_FRONTEND_BUILD=1` and copy the
# frontend derivation's `dist/` where `rust-embed` expects it.
#
# Only `-p ananke -p anankectl` are built — the calibration crates are
# excluded on purpose (they are not shipped, and keeping them out keeps the
# closure smaller).

{ pkgs, lib, version, src }:

let
  # The service ships the stable toolchain; the devShell's nightly is separate.
  rustPlatform = pkgs.makeRustPlatform {
    cargo = pkgs.rust-bin.stable.latest.cargo;
    rustc = pkgs.rust-bin.stable.latest.rust;
  };

  # Frontend-only source: `buildNpmPackage` unpacks a directory source as the
  # package root, so a `sourceRoot` into the repo tree does not work here.
  frontendSrc = lib.cleanSourceWith {
    src = ../frontend;
    filter = path: _type:
      let base = baseNameOf path;
      in base != "node_modules" && base != "dist";
  };

  frontend = pkgs.buildNpmPackage {
    pname = "ananke-frontend";
    inherit version;
    src = frontendSrc;

    # Matches ananke/build.rs and the release workflow.
    npmFlags = [ "--legacy-peer-deps" ];
    npmDepsHash = "sha256-93Au1zwoy8Pl6YjyM1Tm7y6orPbc8OvGG4e0ydIXqSQ=";

    installPhase = ''
      runHook preInstall
      mkdir -p $out
      cp -r dist $out/dist
      runHook postInstall
    '';
  };

  pkg = rustPlatform.buildRustPackage (finalAttrs: {
    pname = "ananke";
    inherit version src;

    cargoBuildFlags = [ "-p" "ananke" "-p" "anankectl" ];
    cargoHash = "sha256-ERIl+iJ7A9E9UPcT6xdsC2pFL9MqmXaAwbgbaQsQWPk=";

    # build.rs would otherwise shell out to npm; the frontend is already
    # built above and copied into place by preBuild.
    env.ANANKE_SKIP_FRONTEND_BUILD = "1";

    # The cargo setup hook adds `cargoUseSystemLibs` to preConfigure by
    # default, which exports LIBSQLITE3_SYS_USE_PKG_CONFIG=1 — that flips
    # libsqlite3-sys off its `bundled` amalgamation build and onto the
    # system-sqlite path, which the sandbox does not have. The workspace
    # deliberately ships the bundled SQLite; honour that.
    dontCargoUseSystemLibs = true;

    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ pkgs.openssl ];

    preBuild = ''
      cp -r ${frontend}/dist frontend/dist
    '';

    # CI owns testing; the sandbox has no network for doCheck's fixtures.
    doCheck = false;

    meta = {
      description = "A GPU/CPU-aware model proxy daemon for LLMs and other AI tools";
      mainProgram = "ananke";
      homepage = "https://github.com/philpax/ananke";
      license = lib.licenses.mit;
      platforms = [ "x86_64-linux" "aarch64-linux" ];
    };
  });
in
{
  default = pkg;

  # `nix run .#anankectl` must resolve to the CLI; `meta.mainProgram` is
  # per-derivation and pinned to the daemon, so the alias is a wrapper.
  anankectl = pkgs.writeShellScriptBin "anankectl" ''
    exec ${pkg}/bin/anankectl "$@"
  '';
}