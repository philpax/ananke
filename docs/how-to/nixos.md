# Install on NixOS

The flake has a module that runs the daemon as a system service.

1. Add the flake to your inputs:

   ```nix
   inputs.ananke.url = "github:philpax/ananke";
   ```

2. Import the module and describe your services. `settings` takes the same keys as the [config file](../reference/configuration.md), and `path` holds the packages whose programs the services run:

   ```nix
   {
     imports = [ ananke.nixosModules.default ];

     services.ananke = {
       enable = true;
       path = [ pkgs.llama-cpp ];
       settings.service = [
         {
           template = "llama-cpp";
           name = "example";
           port = 8200;
           model = "/srv/models/example.gguf";
           context = 8192;
         }
       ];
     };
   }
   ```

   `pkgs.llama-cpp` runs on the CPU unless your nixpkgs is configured with CUDA support.

3. Rebuild the system, and check that the service is up:

   ```sh
   systemctl status ananke
   nix run github:philpax/ananke#anankectl -- status
   ```

In a Nix string, write a placeholder as `"\${port}"`, so that Nix does not expand it.

## The user and the data

The daemon runs as the user `ananke`, which the module creates, and keeps its data in `/var/lib/ananke`. That user has to be able to read the models. To run as another user, set `user` to one that already exists.

For rootless Podman, use a user with a fixed `uid` and `linger = true`, and add `pkgs.podman` to `path`.

## Edit the config from the web dashboard

The file that `settings` produces is read-only, so the dashboard's config editor cannot save it. To edit the config there, write a TOML file yourself and set `configFile` to its path. `settings` is then ignored, and so is the default data directory: the data goes to `.local/share/ananke` in the user's home directory unless the file sets `daemon.data_dir`.

## Change the systemd unit

Anything about the unit that the module has no option for goes in `systemd.services.ananke`. systemd waits 3 minutes for the daemon to stop, so raise `serviceConfig.TimeoutStopSec` if you raise `daemon.shutdown_timeout` beyond that.
