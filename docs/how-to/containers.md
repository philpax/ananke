# Run a service in a container

Add a `[service.container]` table to a service to run it in Docker or Podman. ananke creates the container, follows its logs, and removes it when the service stops.

Before you start:

- The daemon needs permission to use the runtime, and its program on the `PATH`, or its path in `runtime_executable`.
- To use GPUs, the runtime needs [CDI devices](https://github.com/cncf-tags/container-device-interface) for them. The NVIDIA Container Toolkit generates these.
- Pull or build the image. ananke neither pulls nor builds images:

  ```sh
  docker pull ghcr.io/ggml-org/llama.cpp:server-cuda
  ```

The examples use Docker. For Podman, set `runtime = "podman"`. The two differ in their support for CDI, rootless use, and SELinux, and ananke reports an error when the runtime lacks something the service asks for.

## A GGUF model

Mount the directory that holds the model. Give `model` and the other paths as they are on the host, and ananke translates them.

```toml
[[service]]
name = "gemma-4"
template = "llama-cpp"
port = 8202
model = "/srv/models/gemma-4-31B.gguf"
mmproj = "/srv/models/gemma-4-31B-mmproj.gguf"
context = 32768
health = { http = "/health", timeout = "5m" }

[service.container]
runtime = "docker"
image = "ghcr.io/ggml-org/llama.cpp:server-cuda"
network = "host"
gpu_device = "nvidia.com/gpu=${id}"
mounts = [
  { source = "/srv/models", target = "/models", read_only = true },
]
```

## vLLM, or another OpenAI-compatible server

A `command` service supplies the arguments itself, with container paths. This image's entrypoint is already vLLM, so `command` holds only arguments. In bridge mode, the program has to listen on `${listen_host}` and `${listen_port}`.

```toml
[[service]]
name = "diffusiongemma"
template = "command"
port = 8200
command = [
  "--model", "nvidia/diffusiongemma-26B-A4B-it-NVFP4",
  "--max-model-len", "131072",
  "--host", "${listen_host}",
  "--port", "${listen_port}",
]
allocation = { mode = "static", reserve_gb = 23 }
health = { http = "/health", timeout = "10m" }
openai_proxy = { upstream_model = "nvidia/diffusiongemma-26B-A4B-it-NVFP4" }

[service.container]
image = "vllm/vllm-openai:v0.26.0"
network = "bridge"
container_port = 8000
ipc = "host"
env_passthrough = ["HF_TOKEN"]
gpu_device = "nvidia.com/gpu=${id}"
mounts = [
  { source = "/home/you/.cache/huggingface", target = "/root/.cache/huggingface" },
]
```

vLLM needs `ipc = "host"` for its shared memory. `reserve_gb` has to cover what vLLM takes, which its `--gpu-memory-utilization` option controls.

## An image without an entrypoint

Put the program first in `command`:

```toml
[[service]]
name = "qwen3.6-35b"
template = "command"
port = 8205
command = [
  "ninfer-serve", "/artifacts/qwen3_6_35b_a3b.ninfer",
  "--host", "${listen_host}",
  "--port", "${listen_port}",
]
allocation = { mode = "static", reserve_gb = 26 }

[service.container]
image = "ninfer:local"
network = "host"
gpu_device = "nvidia.com/gpu=${id}"
mounts = [
  { source = "/srv/ninfer", target = "/artifacts", read_only = true },
]
```

## Check that it works

Start the service and read its output, which arrives as a single `combined` stream:

```sh
anankectl start gemma-4
anankectl logs gemma-4
```

[Container settings](../reference/containers.md) describes each field, and [How ananke manages containers](../explanation/containers.md) explains what happens to a container when ananke stops or crashes.
