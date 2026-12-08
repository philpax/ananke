# Development shell for the ananke repo, absorbing the old shell.nix.
#
# Provides a nightly Rust toolchain (the workspace's formatter and the
# `cargo xtask gen-config` generator both require nightly rustdoc), the
# rest of the toolchain, plus an LD_LIBRARY_PATH that exposes
# `libnvidia-ml.so`, which `nvml-wrapper` needs to dlopen at runtime.
# On NixOS the driver libraries live under /run/opengl-driver/lib rather
# than a distro-standard /usr/lib path, so a plain `cargo run` against
# `target/release/ananke` fails NVML init without this shell. Enter with
# `nix develop` from the repo root.
#
# Deployment (systemd unit, package, etc.) lives in nix/modules/default.nix
# — this shell is strictly for local dev + calibration runs.

{ pkgs }:

let
  # The overlay-recommended floating-nightly selector. Deliberately not
  # `nightly.latest.default`, which hard-fails evaluation on dates where a
  # component is missing; the flake.lock overlay rev still pins which
  # nightlies are available. The generator's rustdoc format-version guard
  # is the safety net against a format rollover.
  rustNightly = pkgs.rust-bin.selectLatestNightlyWith (toolchain:
    toolchain.default.override {
      extensions = [ "rust-analyzer" "rust-src" ];
    });
in
pkgs.mkShell {
  nativeBuildInputs = [
    rustNightly
    pkgs.pkg-config
  ];

  buildInputs = [
    pkgs.openssl
  ];

  # Stress + calibration scripts run through uv. Node matches CI (Node 24)
  # so `npm run gen-types` and friends work inside the shell.
  #
  # We deliberately don't pull in llama.cpp here — on NixOS it's installed
  # system-wide (e.g. via the graphics module), and the daemon + calibration
  # harness spawn whichever `llama-server` is first on PATH. Adding a pinned
  # copy from nixpkgs would often diverge from the system GPU driver's CUDA
  # version, which is worse than "use what the host has".
  packages = [
    pkgs.uv
    pkgs.python312
    pkgs.nodejs_24
  ];

  shellHook = ''
    # NVIDIA driver libraries. /run/opengl-driver/lib is populated by the
    # hardware.nvidia NixOS module; if you're on a non-NixOS host the dir
    # may not exist, in which case the daemon falls back to CPU-only
    # (which is fine for unit tests but useless for calibration).
    if [ -e /run/opengl-driver/lib ]; then
      export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi

    # Colourful backtraces during cargo test runs.
    export RUST_BACKTRACE=1

    echo "ananke dev shell ready"
    echo "  rustc:      $(rustc --version 2>/dev/null || echo 'missing')"
    echo "  cargo:      $(cargo --version 2>/dev/null || echo 'missing')"
    echo "  uv:         $(uv --version 2>/dev/null || echo missing)"
    echo "  nvml libs:  ''${LD_LIBRARY_PATH:-<not set>}"
  '';
}