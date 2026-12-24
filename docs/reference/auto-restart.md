# Auto-restart settings

`[service.auto_restart]` configures the watchdogs that restart a service which still runs but no longer works, and the optional periodic restart. [Auto-restart](../explanation/auto-restart.md) explains what each one looks for.

```toml
[service.auto_restart]
error_rate = { max_error_rate = 0.3, min_requests = 50 }
periodic = { interval = "6h", mode = "on-idle" }
ttft_stall = false
max_restarts = 5
```

Each trigger takes `false`, `true`, or a table that also turns it on. `periodic` has to be a table, because it needs an `interval`. A service that sets anything here ignores `[defaults.auto_restart]` completely, and a service that [extends](../how-to/share-settings.md) another replaces the whole table too.

<!-- fields: RawAutoRestart -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `error_rate` | bool or table | on, with the defaults below | Restart when too many requests fail. |
| `periodic` | bool or table | off | Restart after a fixed time. |
| `ttft_stall` | bool or table | on, with the defaults below | Restart when streaming requests get no answer. |
| `generation_stall` | bool or table | on for `llama-cpp` services, off for `command` services | Restart when llama.cpp stops making progress on its requests. Needs its `/metrics` endpoint, which ananke turns on for a `llama-cpp` service unless `metrics = false`. |
| `spec_collapse` | bool or table | on when `spec_type` is set, otherwise off | Restart when speculative decoding stops accepting any draft tokens. A service without `spec_type` cannot turn it on. |
| `min_uptime` | duration string | `5m` | How long a service has to run before `error_rate`, `generation_stall`, or `spec_collapse` may restart it. |
| `max_restarts` | u32 | `3` | How many restarts the watchdogs may make within `flap_window`. The next one disables the service instead, with the reason `auto_restart_loop`. Periodic restarts do not count. |
| `flap_window` | duration string | `30m` | The time over which `max_restarts` is counted. |

## `error_rate`

<!-- fields: RawErrorRateSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `window` | duration string | `2m` | How far back to look, within the current run. |
| `max_error_rate` | f64 | `0.5` | The share of requests that have to fail: more than 0, and at most 1. |
| `min_requests` | u32 | `20` | How many requests the window needs before the share means anything. |
| `poll_interval` | duration string | `30s` | Time between checks. |
| `error_statuses` | string | `5xx` | Which HTTP statuses count as failures: `"5xx"` or `"4xx+5xx"`. |

## `ttft_stall`

<!-- fields: RawTtftStallSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `timeout` | duration string | `5m` | How long a streaming request may wait while the whole service sends nothing. |

## `generation_stall`

A `command` service can turn this on if its program serves llama.cpp-compatible counters at `/metrics` on the service's private port. If they are missing, ananke logs one warning and the watchdog does nothing.

<!-- fields: RawGenerationStallSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `timeout` | duration string | `5m` | How long the counters may stand still while a request is in flight. |
| `poll_interval` | duration string | `30s` | Time between checks. |

## `spec_collapse`

<!-- fields: RawSpecCollapseSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `window` | duration string | `2m` | How far back to look, within the current run, by when each request ended. |
| `min_draft_tokens` | u64 | `200` | How many draft tokens the window needs before the absence of accepted ones means anything. |
| `poll_interval` | duration string | `30s` | Time between checks. |

## `periodic`

<!-- fields: RawPeriodicSettings -->

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `interval` | duration string | *required* | How long the service runs, once it is ready, before a restart is due. |
| `mode` | string | `on-request` | When to restart after that. `"immediate"` finishes the requests in flight and restarts. `"on-idle"` waits until there are none, which may never happen on a busy service. `"on-request"` restarts for the next request, which waits for the new process. |
