# A host that uses `services.ananke`, for the flake's check. CI hands the
# config it renders to the offline validator.
{ pkgs, ... }:

{
  services.ananke = {
    enable = true;
    path = [ pkgs.podman ];
    settings = {
      daemon = {
        management_listen = "0.0.0.0:7071";
        allow_external_management = true;
      };
      service = [
        {
          template = "llama-cpp";
          name = "llama";
          port = 8200;
          model = "/srv/models/sample.gguf";
          context = 8192;
          devices.split = "tensor";
          metadata.discord_visible = true;
          sampling.temperature = 1;
          auto_restart = {
            ttft_stall = false;
            error_rate.max_error_rate = 0.5;
          };
        }
        {
          template = "command";
          name = "script";
          port = 8201;
          command = [ (pkgs.writeShellScript "serve" "exec serve --port $1") "\${port}" ];
          allocation = {
            mode = "dynamic";
            min_vram_gb = 2;
            max_vram_gb = 20.5;
          };
        }
        {
          template = "command";
          name = "container";
          port = 8202;
          command = [ "serve" "--host" "\${listen_host}" "--port" "\${listen_port}" ];
          allocation = {
            mode = "static";
            reserve_gb = 26;
          };
          container = {
            runtime = "podman";
            image = "sample:local";
            network = "host";
            gpu_device = "nvidia.com/gpu=\${id}";
            mounts = [{ source = "/srv/models"; target = "/models"; read_only = true; }];
          };
        }
      ];
    };
  };
}
