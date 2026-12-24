# llama-cpp service settings

`template = "llama-cpp"` serves a GGUF model with llama.cpp's `llama-server`. ananke builds the command line itself and works out how much memory the model needs, so `model` is the only setting it requires beyond the [common ones](services.md).

```toml
[[service]]
name = "gemma-4"
template = "llama-cpp"
port = 8200
model = "/srv/models/gemma-4-31B.gguf"
mmproj = "/srv/models/gemma-4-31B-mmproj.gguf"
context = 32768
flash_attn = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"

[service.sampling]
temperature = 0.7
top_p = 0.95
```

ananke refuses to start a model whose architecture it does not recognise, unless you [reserve its memory yourself](#architectures-ananke-does-not-recognise).

<!-- fields: RawLlamaCppService -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `runtime` | table | mainline llama.cpp | Which build of llama.cpp the service uses. See [Runtime](#runtime). |
| `model` | path | *required* | Path to the GGUF model file. |
| `mmproj` | path | none | Path to a vision projector GGUF, for a model that accepts images. |
| `context` | u32 | none (estimated as `4096`) | Context window in tokens (`-c`). Always set it: when it is unset, the estimate assumes 4096 tokens, but llama-server picks its own size. |
| `n_gpu_layers` | i32 | all layers | Number of layers to offload to GPU. Negative or unset offloads all layers. Must be `0` under `placement = "cpu-only"`. |
| `expert_offload` | u32 or string | `off` | How many of a mixture-of-experts model's experts go to host memory: `"off"`, `"auto"`, or a number of layers. See [Expert offload](#expert-offload). |
| `flash_attn` | bool | `false` | Enable flash attention. Required for quantised KV cache types (`cache_type_k`/`cache_type_v` other than `f16`) on mainline llama.cpp; ik_llama handles quantised caches without this flag. |
| `cache_type_k` | string | `f16` | KV cache type for keys. Non-`f16` values require `flash_attn = true` (mainline only; ik_llama is exempt). |
| `cache_type_v` | string | `f16` | KV cache type for values. Non-`f16` values require `flash_attn = true` (mainline only; ik_llama is exempt). |
| `mmap` | bool | `true` | Memory-map the model file. |
| `mlock` | bool | `false` | Lock the model in RAM (prevents swapping). |
| `parallel` | u32 | `1` | Request parallelism (`-np`). With a non-unified KV this splits the context budget across slots, so each request caps at `context / parallel`. |
| `spec_type` | string | none | Speculative-decoding type passed to `--spec-type` (e.g. `"draft-mtp"` for multi-token prediction). |
| `spec_draft_n_max` | u32 | none | Max draft tokens per step (`--spec-draft-n-max`). Only meaningful when `spec_type` is set. |
| `draft_model` | path | none | Separate draft-model GGUF for speculative decoding (`-md` / `--model-draft`). Requires `spec_type` to be set. |
| `kv_unified` | bool | `false` | Use a single unified KV cache pool shared across all parallel slots (`-kvu` / `--kv-unified`). With `parallel > 1`, idle slots lend their share to active ones; total KV footprint is unchanged. |
| `cache_idle_slots` | bool | `true` | When `false`, pass `--no-cache-idle-slots` so idle slots' prompt-cache state is dropped (a stability mitigation). |
| `cache_ram_mb` | u32 | `8192` | Host RAM cap for llama-server's prompt cache (`-cram`), which holds serialized evicted prompts so a returning conversation skips reprocessing. Always passed through explicitly, so the packer's host reservation and the runtime's cap are the same number; `0` disables the cache and frees the reservation with it. |
| `metrics` | bool | `false`, but auto-enabled while the `generation_stall` watchdog is on | Expose llama-server's Prometheus `/metrics` endpoint. The generation-stall watchdog needs it and passes `--metrics` automatically while active; an explicit `metrics = false` suppresses the flag and disables that watchdog. |
| `slots` | bool | `false` | Expose the `/slots` introspection endpoint. Note: reveals prompt contents - avoid on network-reachable ports. |
| `batch_size` | u32 | none | Context batch size (`-b`). |
| `ubatch_size` | u32 | none | Physical batch size (`-ub`). |
| `threads` | u32 | none | Number of CPU threads (`-t`). |
| `threads_batch` | u32 | none | Number of CPU threads for batch processing (`-tb`). |
| `numa` | string | none | NUMA thread-and-memory placement strategy (`--numa`): `"distribute"`, `"isolate"`, `"numactl"`. Unset leaves llama.cpp's default. |
| `jinja` | bool | `false` | Use Jinja chat templates. |
| `chat_template_file` | path | none | Path to a custom chat template file. |
| `override_tensor` | array of string | none | Tensor placement rules (`-ot`), such as `[ "blk\\.(1[6-9])\\.ffn_(up\|down)_exps\\.=CPU" ]`. Rejected with the `row` and `tensor` split modes. |
| `sampling` | table | none | Default sampling parameters. See [Sampling](#sampling). |
| `estimation` | table | none | Corrections to the memory estimate. See [Estimation](#estimation). |
| `llama_server` | path | daemon's `llama_server` or `$PATH` | Per-service override of the llama-server executable. Has no effect when `launcher` is set. |
| `launcher` | array of string | none | A command line that replaces `llama-server -m <model> ...`. See [Launching llama-server](#launching-llama-server). |
| `container` | table | none | Run the service in a container. See [Container settings](containers.md). |

## Expert offload

`expert_offload` moves the expert tensors of a mixture-of-experts model to host memory, while the attention layers and the KV cache stay on the GPU. Any value but `"off"` needs `devices.placement = "hybrid"`.

- `"off"` moves nothing. A hybrid service that does not fit puts whole layers in host memory instead.
- `"auto"` moves only the experts that do not fit in the memory that is free when the service starts. It fills every allowed GPU before it uses host memory.
- A number is passed to llama-server as `--n-cpu-moe`, whether or not more would fit. Mainline llama.cpp counts that many layers from the first, including any without experts, and ik_llama.cpp counts expert layers from the last.

ananke turns `"auto"` into `--n-cpu-moe` too. To choose the tensors by hand, leave this `"off"` and set `override_tensor`. [Fit a large MoE model with expert offload](../how-to/moe-offload.md) walks through all three.

## Launching llama-server

ananke runs the `llama_server` executable, which can be a wrapper script that accepts the same arguments. Set it for every service under [`[daemon]`](configuration.md#daemon), or for one service here.

Use `launcher` when the arguments have to be rearranged. It is a whole command line, in which `${args}` stands for everything ananke would have passed apart from `-m <model>`:

```toml
[[service]]
name = "wrapped"
template = "llama-cpp"
port = 8201
model = "/srv/models/model.gguf"
context = 32768
launcher = ["/opt/llama-wrapper.sh", "${model}", "${args}"]
```

The [other placeholders](services.md#placeholders) work too. To run llama-server in a container, use a [`container` block](containers.md) rather than a launcher.

## Runtime

`[service.runtime]` selects the [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) fork, which needs a `llama_server` built from it. Without this table, ananke assumes mainline llama.cpp. The fork has its own form of `spec_type`, such as `"mtp:n_max=4,p_min=0.5"`, and ananke does not count the memory that this kind of speculation uses.

```toml
[service.runtime]
kind = "ik-llama"
mla = 1
dsa = true
```

<!-- fields: RawRuntime RawIkSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `kind` | string | *required* | `"llama-cpp"` or `"ik-llama"`. |
| `mla` | u32 | none | MLA kernel mode (`-mla`, 0-3). Mode 1 is recommended alongside `dsa = true`: mode 3 gains about 8% shallow prefill but collapses DSA's deep-prefill advantage. |
| `dsa` | bool | none | Enable DSA sparse attention (`-dsa -fidx`). Requires f16 KV. |
| `attn_max_batch` | u32 | none | Attention scratch cap in MiB (`-amb`). |
| `runtime_repack` | bool | none | Repack quants for CPU at load (`-rtr`). Adds load time, and is unnecessary for the already-CPU-fast KS quants. |

## Sampling

`[service.sampling]` sets the server's default sampling parameters. A request can still give its own.

<!-- fields: SamplingConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `temperature` | f32 | none | Sampling temperature. |
| `top_p` | f32 | none | Nucleus sampling threshold. |
| `top_k` | u32 | none | Top-k sampling limit. |
| `min_p` | f32 | none | Minimum-p sampling threshold. |
| `repeat_penalty` | f32 | none | Repeat penalty applied to generated tokens. |

## Estimation

`[service.estimation]` corrects the [memory estimate](../explanation/memory-model.md) for a model it gets wrong.

<!-- fields: EstimationConfig -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `compute_buffer_mb` | u32 | none | The size of the compute buffer on each GPU, in MiB, instead of the estimate. |
| `safety_factor` | f32 | none | Accepted, but not used yet. To keep more memory free, set [`devices.gpu_headroom_mb`](services.md#devices). |

## Architectures ananke does not recognise

Give the service a `placement_override`, which replaces the estimate with a figure of your own for each device, in MiB:

```toml
[[service]]
name = "new-model"
template = "llama-cpp"
port = 8202
model = "/srv/models/new-model.gguf"
context = 8192

[service.devices]
placement_override = { "gpu:0" = 18000 }
```
