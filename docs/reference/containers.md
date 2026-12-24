# Container settings

A `[service.container]` table runs a service of either template in Docker or Podman. The template still decides the arguments; the table decides where they run. [Run a service in a container](../how-to/containers.md) has complete examples, and [How ananke manages containers](../explanation/containers.md) covers what happens when something fails.

<!-- fields: RawContainerConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `runtime` | string | `docker` | Container runtime to drive. One of `"docker"`, `"podman"`. |
| `runtime_executable` | string | the runtime name | Path to the runtime's program, when it is not on the daemon's `$PATH`. |
| `image` | string | *required* | Image to run, such as `vllm/vllm-openai:v0.26.0`. ananke neither pulls nor builds images, so it has to be in the runtime's local store already. |
| `entrypoint` | string | the image's own | Replaces the image's entrypoint. `llama_server` has no effect in a container, so this is also how to choose the program for a `llama-cpp` service. |
| `workdir` | string | the image's own | Working directory inside the container. |
| `network` | string | `bridge` | `"bridge"` or `"host"`. See [Networking](#networking). |
| `container_port` | u16 | *required in bridge mode* | Port the program listens on inside a bridge-networked container. Rejected with host networking. |
| `ipc` | string | `private` | IPC namespace, one of `"private"`, `"host"`. `host` shares the host `/dev/shm`, which vLLM and other multi-worker runtimes need. |
| `gpu_device` | string | none | CDI name of a GPU, such as `nvidia.com/gpu=${id}`, with `${id}` exactly once. Unset, the container gets no GPU. See [GPUs](#gpus). |
| `mounts` | array of table | none | Bind mounts. See [Mounts](#mounts). |
| `extra_publications` | array of table | none | Ports to publish besides the service's own, in bridge mode only. See [Extra publications](#extra-publications). |
| `env` | map string → string | none | Environment variables, on top of the service's own `env`. See [Environment](#environment). |
| `env_passthrough` | array of string | none | Names of variables to forward from the daemon's environment, such as `["HF_TOKEN"]`. |
| `labels` | map string → string | none | Labels for the container. Names that start with `io.ananke.` are reserved. |

`launcher` and `shutdown_command` are rejected in a service with this table, because the container replaces what they do.

## Networking

ananke connects to a private port on the host. What the program has to listen on depends on `network`:

| | `network = "bridge"` | `network = "host"` |
| --- | --- | --- |
| `${listen_host}` | `0.0.0.0` | `127.0.0.1` |
| `${listen_port}`, `${port}` | `container_port` | the private port |
| `${host_port}` | the private port | the private port |
| Published | `127.0.0.1:<private_port>` to `container_port` | nothing |

A bridge-networked `command` service has to use both `${listen_host}` and `${listen_port}` in its command or environment, or the config is rejected. Use host networking for a program whose address cannot be set. ananke sets the address of a `llama-cpp` service itself.

## Environment

A container gets only the variables the service declares: `env`, then `container.env` on top. It never inherits the daemon's environment.

`env_passthrough` forwards variables from the daemon's environment by name, for secrets such as `HF_TOKEN`. The values never leave the runtime invocation: the API, the command preview, and the logs show only the names.

## Mounts

The program sees only the host paths you mount.

<!-- fields: RawContainerMount -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `source` | string | *required* | Absolute host path. Must exist when the container is created. |
| `target` | string | *required* | Absolute container path. Two mounts may not share a target. |
| `read_only` | bool | `false` | Mount read-only. |
| `selinux` | string | none | SELinux relabel policy, one of `"z"`, `"Z"` (`z` is shared, `Z` is private). Omit on systems without SELinux. |

A `command` service has to use container paths in its arguments. For a `llama-cpp` service, ananke translates `model`, `mmproj`, `draft_model`, and `chat_template_file` through the mounts, using the longest matching `source`. It does not follow symbolic links. A path that no mount covers stops the service from starting, with an error that names it. ananke does not translate paths in `extra_args`.

## GPUs

`gpu_device` is a [CDI](https://github.com/cncf-tags/container-device-interface) device name, repeated for each GPU that ananke chose. With `nvidia.com/gpu=${id}` and GPUs 0 and 2, the container gets `nvidia.com/gpu=0` and `nvidia.com/gpu=2`. If the runtime cannot provide a device, the service does not start. ananke never falls back to mounting `/dev/nvidia*`, which would expose every GPU.

## Extra publications

Ports to publish beyond the service's own, in bridge mode only.

<!-- fields: RawPortPublication -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `host_ip` | string | `127.0.0.1` | Host address to bind. The default keeps the port off the network, matching the service endpoint's own publication. |
| `host_port` | u16 | *required* | Host-side port. |
| `container_port` | u16 | *required* | Container-side port. |
| `protocol` | string | `tcp` | One of `"tcp"`, `"udp"`. |

## Logs

The runtimes do not say which stream a line came from, so a container's output is stored as one `combined` stream. A filter for `stdout` or `stderr` does not match it.
