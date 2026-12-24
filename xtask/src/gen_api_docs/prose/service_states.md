Each service is in exactly one state at any time. The state machine drives lifecycle transitions, idle eviction, and health-gated startup.

### States

| State | Code | Description |
| --- | --- | --- |
| `idle` | 0 | Not running, ready to start on demand. |
| `starting` | 1 | Spawn requested, awaiting health check. |
| `running` | 2 | Process is alive and healthy. |
| `draining` | 3 | Graceful shutdown in progress; in-flight requests completing. |
| `stopped` | 4 | Process exited cleanly (drain complete or stopped). |
| `evicted` | 5 | Evicted to free VRAM for a higher-priority service. |
| `failed` | 6 | Process crashed; retrying with exponential backoff. |
| `disabled` | 7 | Administratively disabled; will not start until enabled. |
| `unknown` | 8 | No supervisor handle exists (used in Prometheus only). |

### Placement verdicts

A service's placement preview reports `fits` when strict placement succeeds against observed free memory and the remaining reservations. A service that is `starting`, `running`, or `draining` reports `fits` because its allocation is already held.

`needs_eviction` means an eligible prefix of managed peers provides enough capacity for a strict placement after reclamation. Eligibility follows the supervisor's priority, lifecycle, startup, and dynamic-allocation rules. Each selected peer's per-device MiB pledge is added to observed free memory, capped at the device's total capacity, and only selected peers are removed from the reservation table. External pressure and protected peers remain constraints. Reclaim credit uses pledges rather than measured per-device residency, so an unmaterialized or oversized pledge can overstate physical reclamation. Its shortfalls name the devices where currently-free memory came up short, so a caller can colour-code them.

`does_not_fit` means no placement succeeds after all currently eligible peers are removed under that model. Its shortfalls report the remaining device deficits. Fitting on empty hardware alone does not imply `needs_eviction`.

For a verdict, a peer counts as busy until 30 seconds after its last request ended, so a service that it blocks reports a steady `does_not_fit` instead of changing with every request. A peer that has served no request counts as idle. Peers that can be evicted while busy, because of their priority or dynamic allocation, are not affected. A start request does not wait for the 30 seconds: it may evict a peer as soon as that peer is idle, so it can succeed while the service still reports `does_not_fit`.

A verdict also follows observed free memory. When that hovers exactly at the size a service needs, the verdict can still change from one sample to the next.

### Disabled reasons

A `disabled` service says why in `disabled_reason`, which the service list, the service detail, and the `state_changed` event carry exactly when the state is `disabled`:

| Reason | Description |
| --- | --- |
| `launch_failed` | The process failed to launch 3 times (retry cap exceeded). |
| `health_timeout` | The health check didn't pass within the timeout. |
| `oom` | The process was killed by the OOM killer. |
| `user_disabled` | An operator disabled the service via the management API. |
| `auto_restart_loop` | Auto-restart fired more times than its flap cap allowed within the flap window; the service launched but kept degrading in service (as opposed to `launch_failed`, where it never launched), so it is disabled rather than restarted again. |

`user_disabled` is stored in the database, so it outlasts a daemon restart and ends only when the service is enabled. The other reasons clear on a restart, unless an operator disables the service again on top of one, which changes the reason to `user_disabled`.

### Transitions

- `idle → starting`: spawn requested (first request or persistent watcher).
- `starting → running`: health check passed.
- `starting → failed`: launch failed (retry 0–2).
- `starting → disabled`: health check timed out → `health_timeout`, or the process was OOM-killed twice → `oom`.
- `starting → idle`: stopped or evicted before the health check passed, or OOM-killed once.
- `starting → stopped`: the daemon shut down, or a config reload removed the service, before the health check passed.
- `running → draining`: drain requested (stop, evict, or shutdown).
- `running → stopped`: process exited.
- `running → disabled`: the auto-restart flap cap was tripped → `auto_restart_loop`.
- `draining → idle`: drain complete.
- `draining → stopped`: process exited during drain.
- `stopped → starting`: re-spawn requested.
- `failed → failed`: retry backoff elapsed (increments retry_count).
- `failed → disabled`: retry cap (3) exceeded → `launch_failed`.
- `disabled → idle`: user enable.
- `* → disabled`: user disable.
