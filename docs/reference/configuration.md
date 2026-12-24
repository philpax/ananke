# Configuration file

<!-- The field tables on this page and the other settings pages are generated from crates/config/src/parse/ by `cargo xtask gen-config`. Edit the rest by hand. -->

ananke reads one TOML file. This page covers the file itself and the settings that apply to the whole daemon. Each `[[service]]` block describes one service, and those settings have their own pages:

- [Service settings](services.md), which every service accepts.
- [`llama-cpp` settings](llama-cpp.md), for GGUF models.
- [`command` settings](command.md), for any other program.
- [Container settings](containers.md), for a service that runs in Docker or Podman.
- [Auto-restart settings](auto-restart.md), for the watchdogs.

## Location

The daemon reads the path in the `ANANKE_CONFIG` environment variable, or else the one given with `--config`. With neither, it reads `$XDG_CONFIG_HOME/ananke/config.toml`, or `~/.config/ananke/config.toml` when `XDG_CONFIG_HOME` is unset, or `/etc/ananke/config.toml` when `HOME` is unset too.

## Reloading

The daemon watches the file and applies a saved change without a restart. If the new file is invalid, it logs a warning and keeps the previous settings.

- A new service becomes available, and starts if it is persistent.
- A removed service stops at once. Requests in flight are cut off.
- A changed service keeps running as it is, and most changes apply the next time it starts. `anankectl restart` applies them now.

Restart the daemon after you add or remove a service. ananke hands out the private ports again on each reload, in order of the services' names, so a service that is already running can be given a port it does not use. The OpenAI API then answers `upstream unavailable` for it, and restarting only the service makes it fail its health check. A `command` service with its own [`private_port`](command.md) keeps it.

These settings are read only when the daemon starts:

- In `[daemon]`: `management_listen`, `data_dir`, and `shutdown_timeout`.
- In `[openai_api]`: everything but `max_request_duration`.
- A service's `port`, and `allow_external_services` for the services that exist already.

`anankectl server-config validate <file>` checks a file against a running daemon without applying it.

## Durations

A duration is a string with a whole number and one unit: `"500ms"`, `"30s"`, `"10m"`, or `"2h"`.

## `[daemon]`

```toml
[daemon]
management_listen = "0.0.0.0:7071"
allow_external_management = true
data_dir = "/var/lib/ananke"
llama_server = "/opt/llama.cpp/llama-server"
```

None of ananke's listeners has authentication. If you bind the management API, the OpenAI API, or the per-service proxies to anything but a loopback address, use a network you trust, or put a reverse proxy with TLS and authentication in front. Never expose them to the internet directly.

<!-- fields: DaemonConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `management_listen` | string | `127.0.0.1:7071` | Address of the management API and the web dashboard. |
| `data_dir` | path | `~/.local/share/ananke` | Directory for the database. Under `$XDG_DATA_HOME` instead, if that is set. |
| `shutdown_timeout` | duration string | `120s` | How long the daemon waits for its services to stop when it shuts down. |
| `allow_external_management` | bool | `false` | Has to be `true` for `management_listen` to be anything but a loopback address. The management API has no authentication, so set this only on a network you trust. |
| `allow_external_services` | bool | `false` | Make each service's own `port` reachable from other machines. The OpenAI API has its own address, `openai_api.listen`. |
| `private_port_start` | u16 | `40000` | First of the loopback ports that ananke gives to services. |
| `private_port_end` | u16 | `59999` | Last of those ports. Move the range if another program uses ports in it. |
| `llama_server` | path | `llama-server` (from `$PATH`) | The llama-server program for services that do not set their own. |

## `[openai_api]`

One endpoint for every model. It reads the `model` field of a request and passes the request to the service with that name, starting the service first if needed. [The API reference](api.md#openai-compatible-api) lists the endpoints.

<!-- fields: OpenAiApiConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `listen` | string | `127.0.0.1:7070` | Address of the OpenAI-compatible API. |
| `enabled` | bool | `true` | Set to `false` to disable the OpenAI API entirely. |
| `max_request_duration` | duration string | `10m` | Max wall-clock duration per proxied request, for services that do not set their own. |
| `allow_cors` | bool | `true` | Allow cross-origin requests from browsers. Set to `false` to block browser-based access. |
| `max_body_mb` | u64 | `64` | Max request body size in MiB. Raise for large or many images (vision payloads are base64-encoded). |

## `[defaults]`

Values for services that do not set their own.

<!-- fields: DefaultsConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `idle_timeout` | duration string | `10m` | Default idle timeout for on-demand services. |
| `priority` | u8 | `50` | Default eviction priority. |
| `start_queue_depth` | u32 | `10` | Default for how many requests may wait for one service to start. |
| `auto_restart` | table | none | [Auto-restart settings](auto-restart.md) for services without an `auto_restart` table of their own. |

## `[devices]`

How much memory ananke leaves alone on each device. A service can add to the GPU figure for itself with [`devices.gpu_headroom_mb`](services.md#devices).

```toml
[devices]
default_gpu_reserved_mb = 1024
gpu_reserved_mb = { "0" = 4096 }

[devices.cpu]
reserved_gb = 8
```

<!-- fields: DevicesConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `gpu_ids` | array of u32 | all visible GPUs | GPU ids that the length of `tensor_split_weights` is checked against. This does not limit where services are placed: `devices.gpu_allow` on a service does. |
| `gpu_reserved_mb` | map string → u64 | empty | Per-GPU VRAM reserve (MiB), keyed by GPU id string. |
| `default_gpu_reserved_mb` | u64 | `0` | VRAM (MiB) kept free on every GPU that lacks a `gpu_reserved_mb` entry. The memory the driver reserves for itself is already excluded from a GPU's capacity, so this does not need to allow for it. |
| `cpu` | table | none | Host RAM settings. |

### `[devices.cpu]`

<!-- fields: CpuConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `reserved_gb` | u64 | `0` | Host RAM (GiB) the daemon keeps free. Bounds how much expert weight a hybrid MoE service may offload to the CPU; a placement that would exceed it is rejected. |
