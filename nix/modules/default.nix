# `services.ananke`: the daemon as a system service.
#
# Anything about the unit that has no option here is set on
# `systemd.services.ananke`, which merges with what this module defines.
{ self }:

{ config, lib, pkgs, ... }:

let
  cfg = config.services.ananke;
  user = config.users.users.${cfg.user};

  # An unset option is `null`. Leaving it out of the file leaves the default to
  # the daemon.
  removeNulls = value:
    if lib.isAttrs value then
      lib.mapAttrs (_: removeNulls) (lib.filterAttrs (_: v: v != null) value)
    else if lib.isList value then map removeNulls value
    else value;
in
{
  options.services.ananke = {
    enable = lib.mkEnableOption "the ananke daemon";

    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.default;
      defaultText = lib.literalExpression "ananke.packages.\${system}.default";
      description = "The package that provides the daemon and the CLI.";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "ananke";
      description = "User the daemon runs as. The module creates the default user; any other must already exist.";
    };

    group = lib.mkOption {
      type = lib.types.str;
      default = if cfg.user == "ananke" then "ananke" else user.group;
      defaultText = lib.literalMD "the user's primary group";
      description = "Group the daemon runs as.";
    };

    path = lib.mkOption {
      type = lib.types.listOf lib.types.package;
      default = [ ];
      example = lib.literalExpression "[ pkgs.llama-cpp pkgs.podman ]";
      description = "Packages whose programs the daemon and its services can run by name, such as `llama-server`.";
    };

    settings = lib.mkOption {
      type = lib.types.submodule {
        options = import ../config-options.nix { inherit lib; };
        config.daemon.data_dir = lib.mkDefault "/var/lib/ananke";
      };
      default = { };
      description = "The daemon's configuration, with the keys of its TOML file. See docs/reference/configuration.md.";
    };

    configFile = lib.mkOption {
      type = lib.types.path;
      default = (pkgs.formats.toml { }).generate "ananke.toml" (removeNulls cfg.settings);
      defaultText = lib.literalMD "a file rendered from `settings`";
      description = "Config file to use instead of `settings`. The rendered file is read-only, so the web UI can only save its config editor to a file given here.";
      example = "/etc/ananke/config.toml";
    };
  };

  config = lib.mkIf cfg.enable {
    users.users = lib.mkIf (cfg.user == "ananke") {
      ananke = {
        isSystemUser = true;
        # A `configFile` that sets no `data_dir` puts the data under here.
        home = "/var/lib/ananke";
        inherit (cfg) group;
      };
    };
    users.groups = lib.mkIf (cfg.user == "ananke") { ${cfg.group} = { }; };

    systemd.services.ananke =
      let
        # Rootless Podman needs the user's runtime directory, which a lingering
        # user's manager provides.
        userManager = lib.optional (user.uid != null && user.linger == true) "user@${toString user.uid}.service";
      in
      {
        description = "ananke model proxy daemon";
        wantedBy = [ "multi-user.target" ];
        after = [ "network-online.target" ] ++ userManager;
        wants = [ "network-online.target" ];
        requires = userManager;
        # Rootless Podman needs the setuid `newuidmap`.
        path = cfg.path ++ [ "/run/wrappers" ];
        # Where NixOS puts the NVIDIA driver, which the daemon loads NVML from.
        environment.LD_LIBRARY_PATH = lib.mkDefault "/run/opengl-driver/lib";
        # systemd's `%U` is the system manager's uid here, so a shell finds the
        # user's.
        script = ''
          export XDG_RUNTIME_DIR="/run/user/$(id -u)"
          exec ${cfg.package}/bin/ananke --config ${lib.escapeShellArg cfg.configFile}
        '';
        serviceConfig = {
          User = cfg.user;
          Group = cfg.group;
          StateDirectory = "ananke";
          Restart = "always";
          RestartSec = "10s";
          # The daemon stops its services itself, for up to
          # `daemon.shutdown_timeout`.
          KillMode = "mixed";
          TimeoutStopSec = lib.mkDefault "3min";
        };
      };
  };
}
