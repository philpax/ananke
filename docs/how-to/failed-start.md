# Diagnose a failed start

Start the service from the command line, because the error says more there than most clients show:

```sh
anankectl start my-model
```

Find the message below. If the service failed a moment ago, you may see `is in Failed state; awaiting retry backoff` instead. Wait 2 seconds and try again.

## `child exited during starting`

The program ran and stopped before it was ready. Its output says why:

```sh
anankectl logs my-model
```

To run the same command by hand, copy it from the service's page in the web dashboard, or from `GET /api/services/{name}/command`.

## `No such file or directory`

The program is not where ananke looks for it. Set [`daemon.llama_server`](../reference/configuration.md#daemon) to the full path of `llama-server`, or put its directory on the `PATH` of the daemon, which may differ from that of your shell.

## `health check timed out`

The program did not answer its health check in time, so ananke stopped it and disabled the service.

- If the logs show that it was still loading, raise `timeout` in [`[service.health]`](../reference/services.md#health-check). The default is 3 minutes.
- If it had loaded, `health.http` may be a path that the program does not serve, or the program may listen on another port than `${port}`.
- If you have added or removed a service since the daemon started, [restart the daemon](../reference/configuration.md#reloading). The others may have been given new ports.

Then enable it and start it again:

```sh
anankectl retry my-model
```

## `OOM kill; retrying with larger reservation`

The program was killed within 30 seconds of starting, which usually means that the kernel ran out of host memory. `journalctl -k` confirms it. ananke reserves 40% more memory for the next start, so try once more. After a second kill, it disables the service with the reason `oom`.

A container has no such message. It fails with `child exited during starting`.

## `insufficient_capacity`

The service does not fit, even after evicting everything it may evict. The message gives the device and the amounts. `anankectl devices` shows which services hold memory on each device.

- Another service may be protected by its priority or its lifecycle. [Eviction, priorities, and lifecycles](../explanation/eviction.md) has the rules.
- A program that ananke does not manage may be using the memory.
- The model may be too big. Reduce `context`, or [move experts to host memory](moe-offload.md).
- The [estimate may be too high](#the-memory-estimate-is-wrong).

## `service_blocked`

The services in the way were busy, and stayed busy for 10 seconds. The message names them. Try again later, or give this service a higher `priority`.

## `architecture ... is not recognised`

ananke cannot estimate this model, so it does not start it. The error code is `service_disabled`, but the service is still `idle`, and enabling or retrying it changes nothing. [Reserve its memory yourself](../reference/llama-cpp.md#architectures-ananke-does-not-recognise) with `devices.placement_override`. Ignore the message's advice to set `mode` and `reserve_gb`: only a `command` service accepts them.

## `service_disabled`

A disabled service does not start until you enable it. `anankectl show my-model` gives the reason, and `anankectl retry my-model` enables and starts it. The reasons are `health_timeout`, `oom`, `user_disabled`, and `auto_restart_loop`, which means that a [watchdog](../explanation/auto-restart.md#limits) kept restarting it.

## `unknown placeholder`

A `${name}` in the service's command or environment is misspelt. [Placeholders](../reference/services.md#placeholders) lists the valid ones.

## The memory estimate is wrong

The estimate is too low if llama-server runs out of GPU memory although ananke found room for it, and too high if ananke refuses a model that you know fits. The service's page in the web dashboard shows the estimate.

- Set `context`. Without it, ananke assumes 4096 tokens, but llama-server chooses its own size.
- To leave more room on the GPUs, raise [`devices.gpu_headroom_mb`](../reference/services.md#devices).
- To replace only the compute buffer, set [`estimation.compute_buffer_mb`](../reference/llama-cpp.md#estimation).
- To replace the whole estimate, set `devices.placement_override`.

[The memory model](../explanation/memory-model.md) explains what the estimate consists of.

## An error from Docker or Podman

The message comes from the runtime. The usual causes are an image that has not been pulled or built, a CDI device that does not exist, and a missing mount.

## No GPUs are found

If `anankectl devices` lists only the CPU, look for `NVML init failed` in the daemon's own log. The daemon could not load `libnvidia-ml.so.1`, which comes with the NVIDIA driver. If the message says `Dynamic loading not supported`, you have the `musl` archive: download the `gnu` one. On NixOS outside the [module](nixos.md), set `LD_LIBRARY_PATH=/run/opengl-driver/lib`.
