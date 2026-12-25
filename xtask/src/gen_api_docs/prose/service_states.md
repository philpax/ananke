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
| `failed` | 6 | A start could not be planned or launched, or the process exited on its own. Goes `idle` after 2 to 15 seconds. |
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
| `launch_failed` | Too many [starts failed](configuration.md#failed-starts), the last because the service could not be planned or launched, or exited before its health check passed. |
| `health_timeout` | Too many starts failed, the last because the health check didn't pass within the timeout. |
| `oom` | Too many starts failed, the last because the process was OOM-killed shortly after spawning. |
| `user_disabled` | An operator disabled the service via the management API. |
| `auto_restart_loop` | Auto-restart fired more times than its flap cap allowed within the flap window; the service launched but kept degrading in service (as opposed to `launch_failed`, where it never launched), so it is disabled rather than restarted again. |

`user_disabled` is stored in the database, so it outlasts a daemon restart and ends only when the service is enabled. The other reasons clear on a restart, unless an operator disables the service again on top of one, which changes the reason to `user_disabled`.

### Failures

The service detail explains what went wrong. `last_error` is why the service last failed, and is there until the service next becomes healthy. `recent_failures` lists the newest failures, including those it has recovered from. Both are stored, so they outlast a daemon restart. If the daemon disabled the service because of the last failure, that failure has a `consequence`, such as `disabled after 3 failed starts within 30m`, until an operator enables or disables the service or the daemon restarts. The event and the run's log have it at the end of the `message`. Each failure has a `kind`:

| Kind | Failed start | Description |
| --- | --- | --- |
| `plan_failed` | yes | The start could not be planned, so nothing was launched. The model file could not be read or estimated, or the config does not suit the devices. |
| `launch_failed` | yes | The process or container could not be launched, or another service is on its private port. |
| `exited_early` | yes | The process exited before its health check passed, or within 10 seconds after it timed out. |
| `health_timeout` | yes | The health check didn't pass within the timeout. |
| `oom` | yes | The process was killed with SIGKILL within 30 seconds of spawning, which is taken for the OOM killer. |
| `crashed` | no | The process exited after the service was running. |
| `exit_unconfirmed` | no | The container runtime stopped answering, during a start or later, so it is not known whether the container has ended. The daemon looks for it when it next starts. |
| `auto_restart_loop` | no | Auto-restart tripped its flap cap. |

Failed starts count towards the cap that disables a service, except those that another service keeps off their private port. Each one in the history is also a [`start_failed`](#start_failed) event. A start that is refused its port again and again is there once; see [Failed starts](configuration.md#failed-starts).

### Transitions

- `idle → starting`: spawn requested (first request or persistent watcher).
- `starting → running`: health check passed.
- `starting → failed`: the service could not be launched, or exited before its health check passed.
- `starting → disabled`: the start failed, and was one too many within the flap window.
- `starting → idle`: the health check timed out, the process was OOM-killed, or the service was stopped or evicted before the health check passed.
- `starting → stopped`: the daemon shut down, or a config reload removed the service, before the health check passed.
- `running → draining`: drain requested (stop, evict, or shutdown).
- `running → failed`: the process exited on its own, or its container runtime stopped answering.
- `running → disabled`: the auto-restart flap cap was tripped → `auto_restart_loop`.
- `draining → idle`: drain complete.
- `draining → stopped`: process exited during drain.
- `stopped → starting`: re-spawn requested.
- `failed → idle`: the wait is over.
- `idle → failed`: the start could not be planned.
- `idle → disabled`: the start could not be planned, and was one too many within the flap window.
- `disabled → idle`: user enable.
- `* → disabled`: user disable.
