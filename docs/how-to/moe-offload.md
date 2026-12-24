# Fit a large MoE model with expert offload

Most of a mixture-of-experts model is expert tensors, and each token uses only a few of them. Keeping some of them in host memory lets you run a model that is too big for the GPU, and costs much less speed than moving whole layers.

## Let ananke choose

Set `expert_offload = "auto"`, and allow the service to use host memory with `placement = "hybrid"`:

```toml
[[service]]
name = "qwen3-moe"
template = "llama-cpp"
port = 8300
model = "/srv/models/Qwen3.6-35B-A3B-Q4_K_XL.gguf"
context = 80000
flash_attn = true
cache_type_k = "q8_0"
cache_type_v = "q8_0"
expert_offload = "auto"

[service.devices]
placement = "hybrid"
gpu_headroom_mb = 1024
```

Each time the service starts, ananke moves only the experts that do not fit in the free VRAM. `gpu_headroom_mb` keeps some VRAM free for anything else that uses the card.

The attention layers and the KV cache always stay on the GPU. If they do not fit, reduce `context` or use a smaller `cache_type_k` and `cache_type_v`.

ananke does not evict other services just to keep more experts on the GPU. If the service starts beside another one, more of it goes to host memory, and it runs slower until it is restarted.

## Protect the host's memory

Set aside memory for the rest of the system. ananke does not start a service that would leave less than this:

```toml
[devices.cpu]
reserved_gb = 8
```

## Fix the number of layers

Once you know what works, give a number instead of `"auto"`. ananke passes it to llama-server as `--n-cpu-moe`:

```toml
expert_offload = 16
```

The split is then the same at every start, and ananke does evict other services to make room for it.

## Choose the tensors yourself

Leave `expert_offload` unset, keep `placement = "hybrid"`, and write llama.cpp's `-ot` rules:

```toml
override_tensor = ["blk\\.(1[6-9]|2[0-9])\\.ffn_(up|down)_exps\\.=CPU"]
```

## Check the result

The service's page in the web dashboard shows how much memory it needs on each device, before and after it starts. `GET /api/services/{name}/command` shows the arguments ananke will pass to llama-server.
