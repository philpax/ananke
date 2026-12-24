The OpenAI-compatible API (`/v1/*`) is the primary inference surface. Ananke acts as a smart proxy: it resolves the `model` field in each request to a configured service, ensures the service is running (starting it on-demand if needed), then forwards the request body to the upstream service's private port.

### Proxy behaviour

- The `model` field selects the service. All other fields are passed through
  verbatim to the upstream, apart from the changes listed here.
- Filters may rewrite JSON fields before forwarding (configured per-service
  via `[[service.filters]]`).
- For `openai_proxy` command services, the `model` field is rewritten to
  the upstream's expected name (`openai_proxy.upstream_model`).
- A streaming chat or text completion that leaves
  `stream_options.include_usage` unset is forwarded with it set to `true`
  (see [Streaming](#streaming)).
- For a `llama-cpp` service with speculative decoding, a streaming request
  that leaves `timings_per_token` unset is forwarded with it set to `true`.
- Responses — including SSE streams — are proxied back without buffering.
- Hop-by-hop headers (`connection`, `transfer-encoding`, `keep-alive`) are
  stripped from upstream responses so the browser doesn't misinterpret
  them.

### Streaming

Streaming responses (SSE) are supported on all three POST endpoints. Set `"stream": true` in the request body. The upstream's SSE chunks are proxied to the client as they arrive — there is no buffering.

An upstream reports the token counts of a stream only when the request sets `stream_options.include_usage`, and ananke's token metrics come from those counts. When a streaming request to `/v1/chat/completions` or `/v1/completions` leaves `include_usage` unset, ananke sets it to `true` and keeps any other `stream_options` fields. The stream then ends with the extra chunk that the OpenAI API defines, just before `[DONE]`: its `choices` array is empty, and its `usage` object holds the counts. The chunk is forwarded to the client unmodified, so a client that reads `choices[0]` of every chunk must allow for an empty array.

- A request that sets `include_usage` itself is forwarded as it is. With
  `false`, the stream has no usage chunk and its token counts are not
  recorded.
- To stop ananke from asking on behalf of a service's clients, set
  `set_params = { stream_options = { include_usage = false } }` in the
  service's `[service.filters]`. The filter replaces the whole
  `stream_options` object, including for a client that asks for usage, and
  also adds it to requests that do not stream, which some upstreams reject.

### Llama.cpp-native endpoints

llama-server exposes its own native surface alongside the OpenAI ones, and those paths are served on the same listener: `/tokenize`, `/detokenize`, `/apply-template`, `/completion`, `/infill`, `/embedding`, `/embeddings`, `/rerank`, `/reranking`, `/props`, `/slots`, `/slots/{id}`, `/lora-adapters`, `/health`, `/v1/health`, and `/metrics`. A request to any of them is forwarded **verbatim** — original method, path, query, headers, and body — to the upstream of a `llama-cpp` template service, as long as the service is running (it is started on demand if not).

These routes exist only for `llama-cpp` template services; a request that names a `command`-template service is rejected. Service selection mirrors the rest of the surface:

- A `model` field in the JSON body selects the service, if present.
- Without one, a single configured llama-cpp service is the target — the
  reference single-model setup needs no extra configuration.
- Multiple llama-cpp services without a `model` field is an error naming
  the candidates and the fix.
- With no llama-cpp service at all, the request gets a structured error.

Filters do not apply to these requests (they expect OpenAI-shaped bodies), and they are not recorded for request metrics, matching the per-service proxy. In a multi-llama-cpp daemon, hit the native endpoints that take no model (the GETs, `/slots/{id}`, and model-less POSTs) on the service's own port instead — the per-service proxy forwards everything on `port` directly to that service's upstream.

### 501 stubs

The following OpenAI endpoints return `501 Not Implemented`:

- `/v1/audio/*`
- `/v1/images/*`
- `/v1/files/*`
- `/v1/fine_tuning/*`
- `/v1/batches`
