# command service settings

`template = "command"` runs any program that serves HTTP. It accepts the settings below as well as the [common ones](services.md).

```toml
[[service]]
name = "comfyui"
template = "command"
port = 8188
command = ["/srv/comfyui/start.sh", "--port", "${port}"]

[service.allocation]
mode = "dynamic"
min_reserve_gb = 2
max_reserve_gb = 12

[service.health]
http = "/system_stats"
```

The program has to listen on the port ananke gives it, as `${port}`. [Placeholders](services.md#placeholders) lists the other values it can use.

<!-- fields: RawCommandService -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `command` | array of string | *required* | The program and its arguments. Accepts [placeholders](services.md#placeholders). |
| `workdir` | path | none | Accepted, but not used yet. The program runs in the daemon's working directory. |
| `allocation` | table | *required* | Memory to reserve. See [Allocation](#allocation). |
| `private_port` | u16 | auto-assigned | The port the program listens on. Set it for a program whose port is fixed. Unset, ananke picks one and passes it as `${port}`. |
| `shutdown_command` | array of string | none | A command to run after the process has been stopped, for a wrapper that leaves something running, such as a script that calls `docker run`. Accepts the same placeholders as `command`. |
| `openai_proxy` | table | none | Serve this program through the OpenAI API too. See [OpenAI proxy](#openai-proxy). |
| `container` | table | none | Run the service in a container. See [Container settings](containers.md). |

## Allocation

ananke cannot estimate what a program will use, so a `command` service has to declare it.

- `static` reserves a fixed amount.
- `dynamic` starts by reserving `min_reserve_gb`, and the reservation then follows what the service uses, up to `max_reserve_gb`. [A dynamic service can be stopped while it has requests](../explanation/eviction.md#dynamic-services).

The memory is host RAM for a `cpu-only` service and VRAM for any other.

<!-- fields: RawAllocation -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | string | *required* | `"static"` or `"dynamic"`. |
| `reserve_gb` | f32 | none | Memory to reserve, in GiB. Required for `static`. `vram_gb` is its old name. |
| `min_reserve_gb` | f32 | none | Smallest reservation, in GiB. Required for `dynamic`. `min_vram_gb` is its old name. |
| `max_reserve_gb` | f32 | none | Largest reservation, in GiB, and more than `min_reserve_gb`. Required for `dynamic`. `max_vram_gb` is its old name. |
| `min_borrower_runtime` | duration string | `1m` | `dynamic` only. Accepted, but not used yet. |

## OpenAI proxy

A `command` service is reachable only on its own port by default. An `[service.openai_proxy]` table also adds it to the OpenAI API, for a program that speaks it, such as vLLM, SGLang, or TGI. The service then appears in `/v1/models` under its `name`, and requests for that name start it and are passed on.

```toml
[service.openai_proxy]
upstream_model = "qwen3.6-27b-autoround"
```

Clients use the service's name. ananke replaces it with `upstream_model`, the name the program knows the model by. It does this after the [request filters](services.md#request-filters), so a filter cannot change `model`.

<!-- fields: RawOpenAiProxy -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `upstream_model` | string | none | The name the program knows the model by, such as the one given to vLLM with `--served-model-name`. |

For an embedding model, also set `modality = "embedding"`, so that clients and the web dashboard can tell it from a chat model. The program has to serve `/v1/embeddings` itself.
