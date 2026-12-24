# Auto-restart

A model server that crashes is easy to handle: the process ends, and ananke starts it again when it is next needed. It is harder when the process stays alive but stops working. ananke has watchdogs for that. They are on by default. [Auto-restart settings](../reference/auto-restart.md) lists the thresholds that this page mentions, with their defaults.

## What can go wrong

A server that is still running can fail in three ways:

1. **Requests fail.** Each one gets an HTTP 5xx status.
2. **Requests hang.** The server accepts them and never answers, so there is no status to look at.
3. **Requests return garbage.** The status is 200 and the tokens arrive at normal speed, but they mean nothing.

No single check finds all three, so there is a watchdog for each kind of evidence.

| Watchdog | Finds | Needs | Runs on |
| --- | --- | --- | --- |
| `error_rate` | Failing requests | HTTP status codes | Every service |
| `ttft_stall` | Hanging streaming requests | A streaming response | Every service |
| `generation_stall` | Hanging requests of any kind | llama.cpp's `/metrics` counters | `llama-cpp` services, and `command` services that turn it on |
| `spec_collapse` | Garbage | llama.cpp's draft counts | `llama-cpp` services with `spec_type` |

A `command` service that runs something other than llama.cpp therefore has no watchdog for hanging requests that do not stream, which end only when `max_request_duration` runs out, or for garbage.

## The watchdogs

**`error_rate`** acts when too large a share of the recent requests failed. It also needs a minimum number of requests, because two failures out of two say little. Statuses of 4xx do not count unless you ask for them, as they usually mean that the client made a mistake.

**`ttft_stall`** acts when streaming requests are waiting and the whole service has sent nothing for the length of its `timeout`. A request that queues behind another does not set it off, because the other one is producing output. It watches requests that come through the OpenAI API, not those sent to the service's own port.

**`generation_stall`** acts when requests are in flight and llama.cpp's own counts of processed and generated tokens have not moved for the length of its `timeout`. This also covers requests that do not stream, where ananke sees nothing until the whole answer is ready.

**`spec_collapse`** uses speculative decoding as a test of correctness. A small draft model proposes tokens, and the main model accepts those it agrees with. A healthy pair agrees often. If the main model's state is corrupted, it rejects everything, while still producing tokens at full speed.

The watchdog acts when a run that used to accept draft tokens accepts none of those in its `window`, and there were at least `min_draft_tokens` of them. It requires earlier acceptance because some workloads never accept any: a strict grammar can reject every draft. It looks for none at all rather than few, because a low rate can be normal for difficult text. It counts tokens and not requests, because garbage tends to come in long answers that arrive slowly.

llama.cpp normally reports these counts only at the end of a stream, and a client that gives up never gets there. So ananke sets `timings_per_token` on streaming requests to these services, which adds a few hundred bytes to each chunk. A client can send its own value for that field to avoid this.

`error_rate` and `spec_collapse` work from the records that ananke keeps of each request, which it makes only for `/v1/chat/completions` and `/v1/completions`. Requests to other endpoints, such as embeddings, never set them off.

## Periodic restarts

`periodic` is not a watchdog. It restarts a service that has run for a given time, for servers that are known to get worse with age. It is off by default. By default it waits for the next request and restarts then, so that it also works on a service that is never idle. It can also wait for a quiet moment, or restart at once.

## Limits

Restarting a service unloads a model, so ananke avoids doing it by mistake or in a loop.

- A service has to run for `min_uptime` before `error_rate`, `generation_stall`, or `spec_collapse` can restart it.
- A watchdog looks only at the current run, so a fresh process is not blamed for the last one's failures.
- After `max_restarts` watchdog restarts within `flap_window`, the next one disables the service instead, with the reason `auto_restart_loop`. Restarting is evidently not the cure. Enabling the service again resets the count. Periodic restarts do not count.

## What a restart does

The service stops as it does for an [eviction](eviction.md#what-eviction-does-to-requests), except that after a stall, ananke waits only 5 seconds instead of `max_request_duration`, because the requests are not going to finish. `drain_timeout` and `extended_stream_drain` still follow, so with their defaults it takes about 65 seconds until SIGTERM. An on-demand service then starts again with the next request, and a persistent one within a few seconds.

Every restart is logged, sent as an [`auto_restarted` event](../reference/api.md#events), and stored. The service's page in the web dashboard and `anankectl show` list the latest 10, and the database keeps the latest 50 for each service. The one that disables a service is logged and stored too, but sends a `state_changed` event instead. The Prometheus counter `ananke_auto_restarts_total` counts them all.

## Where the watchdogs come from

Each one was added after a failure that the others missed:

- **`error_rate`**: a Gemma 4 31B service ran for about 8.5 hours, then answered every request with HTTP 500 because its grammar state was stuck. Replayed against that traffic, the defaults act about a minute into the failure, and never during the healthy hours.
- **`ttft_stall`**: the same service sometimes accepted streaming requests and never sent a token.
- **`generation_stall`**: the same kind of hang, in July 2026, with requests that did not stream.
- **`spec_collapse`**: also in July 2026, cancelled requests corrupted llama-server's state after an hour. Every answer was then one token repeated, at a normal 36 tokens per second, for more than 45 minutes. Draft acceptance had been 60 to 100% on each request, and fell to exactly zero.
