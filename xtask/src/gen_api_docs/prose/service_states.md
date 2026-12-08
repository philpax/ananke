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

The reported verdict is sticky in one direction: once a service reports `does_not_fit`, it keeps reporting `does_not_fit` until it fits with at least 5% headroom on every device it would occupy, or it fits strictly on a device no other service has pledged (where the only remaining deficit is fixed driver overhead), or until it is running. The held verdict's shortfalls always come from the freshest computation, so the numbers never go stale while the kind is held. This holds the verdict steady while in-flight requests toggle a blocking peer between busy and idle and while observed free memory wobbles around the fit boundary, so the service list does not flash between fits and does-not-fit. Admission is unaffected: the supervisor still plans placements against the fresh computation.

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
