{
  description = "ananke — a GPU/CPU-aware model proxy daemon for LLMs and other AI tools";

  inputs = {
    # Pinned to the current stable release; a one-line bump when it ages out.
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
    # Provides `rust-bin` for the devShell's nightly and the package's stable
    # toolchain. The rev is recorded in flake.lock.
    rust-overlay.url = "github:oxalica/rust-overlay";
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      lib = nixpkgs.lib;
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = lib.genAttrs systems;

      # The toolchain comes from the rust overlay; `allowUnfree` matches the
      # old shell.nix (some calibration tooling wants it).
      pkgsFor = system:
        import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
          config.allowUnfree = true;
        };

      # The repo source for the Rust build, minus build artifacts, the frontend
      # dependency tree, and VCS state. The flake source is git-filtered, but an
      # explicit filter keeps a dirty local tree from leaking `target/`.
      sourceFor = _:
        lib.cleanSourceWith {
          src = self;
          filter = path: _type:
            let base = baseNameOf path;
            in base != "target"
               && base != "node_modules"
               && base != "result"
               && base != ".git"
               && base != ".worktrees";
        };

      version = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).workspace.package.version;

      # The settings-rendering pipeline, shared by the NixOS module and the
      # sample-config check so the check exercises the module's real path:
      # recursively drop unset (`null`) options, then render the remainder as
      # TOML. `null` is how the generated options encode "unset", and the
      # daemon's own defaults fill the gaps, so stripping them is what keeps a
      # partial settings attrset from emitting empty tables.
      removeNulls = value:
        if builtins.isAttrs value then
          lib.filterAttrs (_: v: v != null) (lib.mapAttrs (_: v: removeNulls v) value)
        else if builtins.isList value then
          map removeNulls value
        else
          value;
      mkTomlRenderer = pkgs:
        let fmt = pkgs.formats.toml { };
        in name: settings: fmt.generate name (removeNulls settings);

      # A production-shaped settings attrset for the sample-config check: a
      # llama-cpp service, a containerized command service, an auto-restart
      # toggle, metadata, and mounts. It is rendered through the same pipeline
      # the module uses and handed to the offline validator in CI.
      sampleSettings = {
        daemon = {
          management_listen = "0.0.0.0:7071";
          allow_external_management = true;
          data_dir = "/var/lib/ananke";
        };
        openai_api = {
          listen = "0.0.0.0:7070";
        };
        service = [
          {
            template = "llama-cpp";
            name = "sample-llama";
            port = 8200;
            model = "/srv/models/sample.gguf";
            context = 8192;
            metadata = {
              class = "medium";
              discord_visible = true;
            };
            auto_restart = {
              error_rate = {
                window = "2m";
                max_error_rate = 0.5;
              };
              min_uptime = "5m";
            };
            idle_timeout = "10m";
          }
          {
            template = "command";
            name = "sample-container";
            port = 8205;
            command = [
              "ninfer-serve"
              "--host"
              "\${listen_host}"
              "--port"
              "\${listen_port}"
            ];
            priority = 70;
            allocation = {
              mode = "static";
              reserve_gb = 26;
            };
            devices = {
              placement = "gpu-only";
            };
            health = {
              http = "/health";
              timeout = "10m";
            };
            openai_proxy = {
              upstream_model = "sample-model";
            };
            container = {
              runtime = "podman";
              image = "ninfer:local";
              network = "host";
              gpu_device = "nvidia.com/gpu=\${id}";
              mounts = [
                {
                  source = "/srv/models";
                  target = "/models";
                  read_only = true;
                }
              ];
              env_passthrough = [ "HF_TOKEN" ];
            };
          }
        ];
      };
    in
    {
      packages = forAllSystems (system:
        let pkgs = pkgsFor system;
        in import ./nix/packages.nix {
          inherit pkgs lib version;
          src = sourceFor system;
        });

      devShells = forAllSystems (system: {
        default = import ./nix/devshell.nix { pkgs = pkgsFor system; };
      });

      checks = forAllSystems (system:
        let pkgs = pkgsFor system;
        in {
          # Renders the sample settings attrset to TOML through the module's
          # own pipeline; CI feeds the output to the offline config validator.
          sample-config = (mkTomlRenderer pkgs) "ananke-sample-config.toml" sampleSettings;
        });

      # System-independent: the module resolves its default package against the
      # host platform at eval time via `self`.
      nixosModules.default = import ./nix/modules/default.nix {
        inherit mkTomlRenderer self;
      };
    };
}