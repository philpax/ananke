{
  description = "ananke: a GPU/CPU-aware model proxy daemon for LLMs and other AI tools";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";
    # The devShell needs nightly for rustfmt.
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, rust-overlay }:
    let
      forAllSystems = f:
        nixpkgs.lib.genAttrs [ "x86_64-linux" "aarch64-linux" ] (system:
          f (nixpkgs.legacyPackages.${system}.extend rust-overlay.overlays.default));
    in
    {
      packages = forAllSystems (pkgs: import ./nix/packages.nix { inherit pkgs; });

      devShells = forAllSystems (pkgs: {
        default = import ./nix/devshell.nix { inherit pkgs; };
      });

      nixosModules.default = import ./nix/modules/default.nix { inherit self; };

      checks = forAllSystems (pkgs: {
        sample-config =
          let
            host = nixpkgs.lib.nixosSystem {
              modules = [
                self.nixosModules.default
                ./nix/sample.nix
                { nixpkgs.hostPlatform = pkgs.stdenv.hostPlatform.system; }
              ];
            };
          in
          # Evaluating the unit checks the rest of the module.
          builtins.seq host.config.systemd.units."ananke.service".text host.config.services.ananke.configFile;
      });
    };
}
