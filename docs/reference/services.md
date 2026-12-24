# Service settings

Every `[[service]]` block accepts these settings, whichever template it uses. The template decides what else it accepts: see [`llama-cpp`](llama-cpp.md) and [`command`](command.md).

```toml
[[service]]
name = "my-model"
template = "llama-cpp"
port = 8200
model = "/srv/models/model.gguf"
context = 32768
lifecycle = "on_demand"
priority = 60

[service.devices]
gpu_allow = [0, 1]

[service.health]
timeout = "10m"
```

<!-- fields: RawService RawServiceCommon -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `template` | string | *required* | `"llama-cpp"` or `"command"`. |
| `name` | string | *required* | Unique service identifier. |
| `extends` | string | none | Name of the service to take unset settings from. See [Share settings between services](../how-to/share-settings.md). |
| `migrate_from` | string | none | The service's previous name. Its history moves to the new name when the daemon starts. See [Rename or replace a service](../how-to/rename-service.md). |
| `port` | u16 | *required* | Port that clients can reach this service on directly. |
| `lifecycle` | string | `"on_demand"` | `"on_demand"` starts the service for a request and stops it when idle. `"persistent"` keeps it running. See [Eviction, priorities, and lifecycles](../explanation/eviction.md). |
| `priority` | u8 | `50` (or `[defaults]` value) | Which services this one may [evict](../explanation/eviction.md) while they are busy: those with a lower number. |
| `idle_timeout` | duration string | `10m` (or `[defaults]` value) | How long an on-demand service stays loaded without a request. |
| `description` | string | none | Description shown in `/api/services` and the web dashboard. |
| `modality` | string | `"chat"` | `"chat"` or `"embedding"`, shown to clients and in the web dashboard. The API leaves the field out for `"chat"`. On a `llama-cpp` service, `"embedding"` also passes `--embeddings`, and the GGUF decides the pooling. |
| `filters` | table | none | Changes made to each request. See [Request filters](#request-filters). |
| `metadata` | map string → toml value | none | Values returned through the API. See [Metadata](#metadata). |
| `devices` | table | none | Which devices the service may use, and how it is split across them. See [Devices](#devices). |
| `extra_args` | array of string | none | Arguments added to the end of llama-server's command line. A `command` service accepts them, but does not use them. |
| `extra_args_append` | array of string | none | Arguments added after the `extra_args` that this service inherits through `extends`, rather than replacing them. |
| `env` | map string → string | none | Environment variables for the process. The values accept [placeholders](#placeholders), except on a `llama-cpp` service outside a container. |
| `env_inherit` | bool | `true` | Whether the process also gets the daemon's environment, which `env` overrides. With `false`, it gets only `env` and `CUDA_VISIBLE_DEVICES`. Containers never inherit it. |
| `health` | table | none | How ananke tells that the service is ready. See [Health check](#health-check). |
| `drain_timeout` | duration string | `30s` | How long to wait after the last request in flight ends before sending SIGTERM. Skipped when there was none. |
| `stop_grace` | duration string | `10s` | How long a running service has to exit after SIGTERM before SIGKILL. A service that is still starting, or that ananke stops for using too much memory, gets a fixed, short time instead. `daemon.shutdown_timeout` still limits the whole of a daemon shutdown. |
| `extended_stream_drain` | duration string | `30s` | Extra time for requests that are still in flight after `drain_timeout`. |
| `max_request_duration` | duration string | `10m` | How long one request may take. Unset, `[openai_api] max_request_duration` applies. |
| `start_queue_depth` | usize | `10` (or `[defaults]` value) | How many requests may wait for this service to start. Further ones are rejected. |
| `tracking` | table | none | Where to measure the service's memory use. See [Tracking](#tracking). |
| `auto_restart` | table | none | Watchdogs that restart a service which has stopped working. See [Auto-restart settings](auto-restart.md). |

## Devices

`[service.devices]` controls which devices a service may use and how it is split across them.

<!-- fields: RawServiceDevices -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `placement` | string | `"gpu-only"` | Whether the service may use GPUs, host memory, or both. The policies are below. |
| `gpu_allow` | array of u32 | all GPUs | The GPUs the service may use, by id. |
| `placement_override` | map string → u64 | none | Memory to reserve on each device, in MiB, instead of the estimate. The keys are `"cpu"` and `"gpu:N"`. It cannot be empty or hold a zero, and `gpu-only` rejects `"cpu"`. |
| `gpu_headroom_mb` | u64 | `0` | VRAM (MiB) to keep free on each GPU when placing this service, on top of what `[devices]` reserves. |
| `split` | string | `"layer"` | How a `llama-cpp` service is divided across GPUs: `"layer"`, `"row"`, or `"tensor"` (`--split-mode`). See [Split modes](#split-modes). |
| `tensor_split_weights` | array of f32 | none | Each GPU's share in the `row` and `tensor` modes: one positive number per allowed GPU, in order of GPU id. Only the ratio matters, to four decimal places. Unset, the shares are equal. |

The placement policies are:

- `gpu-only`: the service has to fit on the GPUs.
- `cpu-only`: the service runs in host memory. `n_gpu_layers` has to be unset or `0`.
- `hybrid`: ananke fills the GPUs first and puts the rest in host memory. With [`expert_offload`](llama-cpp.md#expert-offload), it moves the experts of a mixture-of-experts model before whole layers.

A `command` service gets one GPU: the allowed GPU with the most memory available, preferring one with room for `max_reserve_gb` when the allocation is dynamic. Use `placement_override` to spread it over several.

### Split modes

`split` decides how a `llama-cpp` service is divided when it spans more than one GPU:

- `layer` gives each GPU whole layers, filling one GPU before the next. It needs the least traffic between GPUs.
- `tensor` divides every tensor across the GPUs, which then work in parallel. It can decode faster than `layer` on two matched GPUs, even without a fast link between them, but needs a larger compute buffer.
- `row` is llama.cpp's older version of `tensor`. Without NVLink or PCIe peer-to-peer it is usually slower than `layer`.

`row` and `tensor` need `placement = "gpu-only"`, work only with `llama-cpp` services, and cannot be combined with `override_tensor`. ananke reserves an equal share of the weights, KV cache, and compute buffer on each allowed GPU, and the parts that cannot be divided on the first one.

For GPUs of different speeds, `tensor_split_weights` changes the shares. An RTX 3090 has about 2.6 times the memory bandwidth of an RTX 3060, so this pair could use:

```toml
[service.devices]
split = "tensor"
gpu_allow = [0, 1]
tensor_split_weights = [2.6, 1.0]
```

## Health check

A starting service counts as running once its health check passes. The check is not repeated after that; the [watchdogs](../explanation/auto-restart.md) look after a running service.

<!-- fields: RawHealth -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `http` | string | `/v1/models` | HTTP path that has to answer with a 2xx status before the service counts as running. An empty string disables the check, and the service counts as running as soon as it is spawned. |
| `timeout` | duration string | `3m` | How long a service may take to pass its first probe. When this runs out, the service is stopped and disabled with the reason `health_timeout`. |
| `probe_interval` | duration string | `5s` | Time between probes. Each probe waits up to 2 seconds for an answer. |

## Request filters

`[service.filters]` changes the JSON body of each request on the OpenAI API before it reaches the service.

```toml
[service.filters]
strip_params = ["temperature"]
set_params = { max_tokens = 4096 }
```

<!-- fields: RawFilters -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `strip_params` | array of string | none | JSON keys to remove from the request body. |
| `set_params` | map string → toml value | none | JSON keys to set in the request body, after `strip_params`. |

## Metadata

`[service.metadata]` holds any values you like. ananke does not read them. It returns them from `/v1/models` and `/api/services` for clients to use.

```toml
[service.metadata]
discord_visible = true
```

## Tracking

ananke measures a service's memory by adding up its process and all of that process's children. A wrapper script that starts a container breaks this, because the container's processes are not children of the script. `cgroup_parent` names the cgroup to measure instead. A service with a [`container` block](containers.md) does not need it.

<!-- fields: RawTracking -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `cgroup_parent` | string | none | Cgroup v2 path to measure, including every cgroup below it. It has to be absolute and have no trailing slash, such as `/system.slice/ananke-comfyui.slice`. |

## Placeholders

ananke replaces these in `command`, `shutdown_command`, `launcher`, and the values of `env`. The exception is the `env` of a `llama-cpp` service that runs outside a container, which is passed on as it is written.

| Placeholder | Value |
| --- | --- |
| `${port}`, `${listen_port}` | The port the program has to listen on. |
| `${listen_host}` | The address it has to listen on: `127.0.0.1`, or `0.0.0.0` in a [bridge-networked container](containers.md#networking). |
| `${host_port}` | The port on the host. It differs from `${port}` only in a bridge-networked container. |
| `${gpu_ids}` | The GPUs ananke chose, separated by commas. Empty for a `cpu-only` service. |
| `${reserve_mb}` | The reservation in MiB. Only for a static allocation on one device. `${vram_mb}` is its old name. |
| `${name}` | The service's name. |
| `${model}` | The model's path. Empty for a `command` service. |
| `${args}` | In `launcher` only: every llama-server argument apart from the model. It has to be an entry of its own. |

Only `${` and `$$` are special, so JSON, Jinja templates, and Python format strings need no escaping. `$$` is a literal `$`, so `$${port}` becomes `${port}`. An unknown name, or a `${` with no closing brace, stops the service from starting.

Before version 0.3.0, placeholders were written `{port}`. That form is now ordinary text, so a config that still uses it loads but passes the wrong arguments. The service's page in the web dashboard and `GET /api/services/{name}/command` both show the command a service will run.

A host process also gets `CUDA_VISIBLE_DEVICES`, set to the chosen GPUs.
