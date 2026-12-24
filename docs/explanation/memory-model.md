# The memory model

Before ananke starts a GGUF model, it predicts how much memory llama-server will take on each GPU and on the host. The prediction becomes the service's reservation, which decides where the model goes and [what has to be evicted](eviction.md) for it. This page explains what the prediction consists of. The code is in [`crates/estimate`](../../crates/estimate/).

Some of it is arithmetic: the file says exactly how big the weights are. The rest is modelled, with constants fitted to measurements of real llama-server processes. [The calibration guide](../../calibration/README.md) describes how those are made, and how to measure a new architecture.

## On the GPU

- **Weights.** The size of the tensors, read from the file. llama.cpp keeps the token embeddings in host memory, so they do not count here.
- **KV cache.** What the model remembers of a conversation. It grows with `context`, and `cache_type_k` and `cache_type_v` make it smaller. The formula depends on the architecture: sliding-window models keep less for some layers, and recurrent ones have a state of fixed size.
- **Compute buffer.** Working memory for the calculation itself. One fitted model covers every architecture, with its own coefficients for each combination of runtime, split mode, and architecture. An architecture that nobody has measured uses pooled ones. The first GPU holds a little more than the others. Without `flash_attn`, there is also a table of attention scores to make room for.
- **Vision projector**, if the service has an `mmproj`.
- **Speculative decoding**, [below](#speculative-decoding).
- **A margin of one layer** on each GPU, because llama.cpp cannot always split a model exactly where ananke planned.

## On the host

A service uses host memory even if the whole model is on the GPU:

- **Buffers for the GPU to read.** llama.cpp keeps the inputs of each batch in host memory that is pinned, which means that it cannot be swapped out. They grow with the batch size and the context.
- **The process.** The CUDA runtime, the tokenizer, and other bookkeeping, at a few hundred MiB. It grows with the number of layers and of visible GPUs, and is larger for mixture-of-experts models.
- **The prompt cache.** llama-server keeps the state of earlier conversations, so that it can continue them quickly. `cache_ram_mb` limits it, and is 8 GiB by default. Nothing is allocated at first, but ananke reserves the whole limit, because the cache fills up with use. There are smaller allowances for requests that run in parallel and for the checkpoints llama-server keeps.
- **Weights and KV cache for layers that are not on the GPU.** With [expert offload](../how-to/moe-offload.md), this is most of the model.

mainline llama.cpp and ik_llama.cpp size several of these differently, so each has its own rules and constants.

## Speculative decoding

With `spec_type = "draft-mtp"`, llama.cpp predicts several tokens at once with an extra part of the model. What that costs depends on where the part is:

- **Inside the model file**, as in Qwen 3.6. The weights are loaded either way. It adds a second, small KV cache that is always `f16`, whatever the cache types are, and a compute buffer.
- **In a file of its own**, set with `draft_model`, as for Gemma 4. It uses the main model's KV cache, so it adds only its weights and a compute buffer.

ananke does not model speculative decoding in ik_llama.cpp. A service that uses it there takes more memory than it reserves, so leave room with `gpu_headroom_mb`.

With `parallel` above 1, the context is shared between that many requests unless `kv_unified` is set, so each gets `context / parallel` tokens.

## Learning from each run

Even a good model is off for some services, so ananke compares each prediction with what the service really used at its peak. It keeps one correction for VRAM and one for host memory, and applies them after three runs. A correction can lower a reservation by a fifth or raise it by half, and no more. If one stays far from the prediction, ananke logs a warning about estimator drift.

The corrections are lost when the daemon restarts. They do not apply to a service with a `placement_override` or an `allocation`, because there is no prediction to correct.

Measuring host memory takes some care. llama.cpp maps the model file into memory, so tools such as `top` count the whole file, although the kernel can drop those pages at any time. ananke counts only what the process has really allocated. ik_llama.cpp sometimes reads the weights into memory of its own instead of mapping them, and nothing in the settings says so. ananke recognises this from the measurement.

## When the prediction is wrong

- Set `context`. Without it, ananke assumes 4096 tokens, but llama-server chooses its own size.
- To leave more room on the GPUs, raise [`devices.gpu_headroom_mb`](../reference/services.md#devices).
- To replace only the compute buffer, set [`estimation.compute_buffer_mb`](../reference/llama-cpp.md#estimation).
- To replace the whole prediction, set `devices.placement_override`.
