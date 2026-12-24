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

A service's placement preview reports `fits` when strict placement succeeds against observed free memory and the remaining reservations. A running service reports `fits` because its allocation is already held.

`needs_eviction` means an eligible prefix of managed peers provides enough capacity for a strict placement after reclamation. Eligibility follows the supervisor's priority, lifecycle, startup, and dynamic-allocation rules. Each selected peer's per-device MiB pledge is added to observed free memory, capped at the device's total capacity, and only selected peers are removed from the reservation table. External pressure and protected peers remain constraints. Reclaim credit uses pledges rather than measured per-device residency, so an unmaterialized or oversized pledge can overstate physical reclamation. Its shortfalls name the devices where currently-free memory came up short, so a caller can colour-code them.

`does_not_fit` means no placement succeeds after all currently eligible peers are removed under that model. Its shortfalls report the remaining device deficits. Fitting on empty hardware alone does not imply `needs_eviction`.

A peer that is serving a request usually cannot be evicted, and can be once the request ends, so a blocked service would otherwise alternate between `does_not_fit` and `needs_eviction` with every request. Once a service computes as `does_not_fit`, a later `needs_eviction` is therefore reported as `does_not_fit`, with its own current shortfalls, until 30 seconds have passed since the last `does_not_fit` computation. In practice the verdict becomes `needs_eviction` once the blocking peer has been idle for 30 seconds. `fits` is never held: it is reported as soon as it is computed and ends the hold.

The hold does not cover free memory that hovers exactly at the size a service needs. Such a service can still alternate between `does_not_fit` and `fits`.

The hold affects only what the management API reports. A start request is always planned against current conditions, so it can succeed by evicting an idle peer while the service still reports `does_not_fit`.

### Disabled reasons

A `disabled` service says why in `disabled_reason`, which the service list, the service detail, and the `state_changed` event carry exactly when the state is `disabled`:

| Reason | Description |
| --- | --- |
| `launch_failed` | The process failed to launch 3 times (retry cap exceeded). |
| `health_timeout` | The health check didn't pass within the timeout. |
| `oom` | The process was killed by the OOM killer. |
| `user_disabled` | An operator disabled the service via the management API. |
| `auto_restart_loop` | Auto-restart fired more times than its flap cap allowed within the flap window; the service launched but kept degrading in service (as opposed to `launch_failed`, where it never launched), so it is disabled rather than restarted again. |

### Transitions

- `idle → starting`: spawn requested (first request or persistent watcher).
- `starting → running`: health check passed.
- `starting → failed`: launch failed (retry 0–2).
- `starting → disabled`: health check timed out → `health_timeout`, or the process was OOM-killed twice → `oom`.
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
