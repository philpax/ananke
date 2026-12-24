The OpenAI-compatible API (`/v1/*`) is the primary inference surface. Ananke acts as a smart proxy: it resolves the `model` field in each request to a configured service, by the service's name or by one of its [aliases](configuration.md#aliases), ensures the service is running (starting it on-demand if needed), then forwards the request body to the upstream service's private port.

### Proxy behaviour

- The `model` field selects the service. All other fields are passed through
  verbatim to the upstream, apart from the changes listed here.
- Filters may rewrite JSON fields before forwarding (configured per-service
  via `[service.filters]`).
- For a request that names an alias, `model` is rewritten to the service's
  name before the filters, and the alias's `set_params` are written to the
  body after them.
- For `openai_proxy` command services, the `model` field is rewritten to
  the upstream's expected name (`openai_proxy.upstream_model`).
- A streaming chat or text completion that leaves
  `stream_options.include_usage` unset is forwarded with it set to `true`,
  unless the service strips `stream_options` (see [Streaming](#streaming)).
- For a `llama-cpp` service with speculative decoding, a streaming request
  that leaves `timings_per_token` unset is forwarded with it set to `true`.
- Responses — including SSE streams — are proxied back without buffering.
- Hop-by-hop headers (`connection`, `transfer-encoding`, `keep-alive`) are
  stripped from upstream responses so the browser doesn't misinterpret
  them.

### Model listing

`GET /v1/models` lists each service on this API under its name, and under each of its aliases, while the service is idle, starting, or running. A service or an alias whose config sets `listed = false` is left out, and neither setting affects the other. Requests that use an unlisted name are still routed, with the same errors as for a listed one. A service that a config reload has just added is listed before it is set up, unless the operator has disabled it, and a request for it can be answered with `service_not_ready` until then.

An entry has some fields that the OpenAI API does not define, and each is left out when it has nothing to say: `modality` for a chat model, `max_input_tokens` and `max_tokens` for a service that does not declare them, and `ananke_metadata` for a service without metadata.

The two limits are the values that the service's config declares (see [Context limits](configuration.md#context-limits)). They tell a client how to size a request. ananke does not enforce them: a request that exceeds a limit is forwarded, and the upstream decides what happens to it.

### Streaming

Streaming responses (SSE) are supported on all three POST endpoints. Set `"stream": true` in the request body. The upstream's SSE chunks are proxied to the client as they arrive — there is no buffering.

ananke's token metrics come from the `usage` object in the upstream's response, and an upstream can leave that object out of a stream unless the request sets `stream_options.include_usage`. When a streaming request to `/v1/chat/completions` or `/v1/completions` leaves `include_usage` unset, ananke sets it to `true` and keeps any other `stream_options` fields. Every chunk is forwarded to the client unmodified, so the option can change what the client receives:

- The OpenAI API defines one extra chunk just before `[DONE]`, with the
  counts in `usage` and an empty `choices` array. A client that reads
  `choices[0]` of every chunk must allow for the empty array.
- llama.cpp sends that chunk for chat completions, and moves its final
  `timings` object onto it. A client that skips chunks with an empty
  `choices` array misses those timings. For text completions, llama.cpp
  sends no extra chunk: `usage` is always on the last text chunk.

A request that sets `include_usage` itself is forwarded as it is. With `false`, an upstream that follows the OpenAI API reports no counts, so none are recorded.

To opt a service out, list `stream_options` in `strip_params` in its `[service.filters]`. ananke then removes the field from every request and does not add it back, which also suits an upstream that rejects it. A client of that service cannot ask for usage either. The service's aliases are opted out with it, unless an alias writes `stream_options` in its own `set_params`.

### Llama.cpp-native endpoints

llama-server exposes its own native surface alongside the OpenAI ones, and those paths are served on the same listener: `/tokenize`, `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/embedding`, `/embeddings`, `/rerank`, `/reranking`, `/props`, `/slots`, `/slots/{id}`, `/lora-adapters`, `/health`, `/v1/health`, and `/metrics`. A request to any of them is forwarded **verbatim** — original method, path, query, headers, and body — to the upstream of a `llama-cpp` template service, as long as the service is running (it is started on demand if not).

These routes exist only for `llama-cpp` template services; a request that names a `command`-template service is rejected. Service selection mirrors the rest of the surface:

- A `model` field in the JSON body selects the service, if present, by its
  name or by an alias.
- Without one, a single configured llama-cpp service is the target — the
  reference single-model setup needs no extra configuration.
- Multiple llama-cpp services without a `model` field is an error naming
  the candidates and the fix.
- With no llama-cpp service at all, the request gets a structured error.

Filters and an alias's `set_params` do not apply to these requests (they expect OpenAI-shaped bodies), and they are not recorded for request metrics, matching the per-service proxy. In a multi-llama-cpp daemon, hit the native endpoints that take no model (the GETs, `/slots/{id}`, and model-less POSTs) on the service's own port instead — the per-service proxy forwards everything on `port` directly to that service's upstream.

### 501 stubs

The following OpenAI endpoints return `501 Not Implemented`:

- `/v1/audio/*`
- `/v1/images/*`
- `/v1/files/*`
- `/v1/fine_tuning/*`
- `/v1/batches`
