# How ananke manages containers

A program that ananke starts directly is its child process, and the kernel stops it when ananke dies. A container belongs to Docker or Podman instead, and can outlive ananke. This page explains how ananke keeps track of its containers anyway. [Run a service in a container](../how-to/containers.md) covers how to set one up.

ananke uses the runtime's command-line program for everything, and never its socket.

## From start to stop

1. ananke records what it is about to create in its database: the service, the run, the runtime, and the container's name.
2. It creates the container without starting it, and records its ID.
3. It starts the container. By now, the database says who owns it.
4. It follows the output with `logs --follow`, and waits for the exit status separately.
5. To stop the container, it sends SIGTERM, and SIGKILL after `stop_grace`. It then collects the rest of the output, and removes the container and its anonymous volumes.

A crash at any point leaves either no container, or one that ananke has a record of.

Each run has its own container, named `ananke-<service>-<run-id>`. With one fixed name per service, a container that could not be removed would stop the service from ever starting again.

`--rm` is deliberately not used. The runtime could then remove a container before ananke had read its output and exit status, and nothing would be left to examine after a crash.

## When ananke stops

On SIGTERM, SIGINT, or SIGQUIT, ananke stops every service and removes its containers. If that overruns `shutdown_timeout`, or 5 seconds for SIGQUIT, it removes whatever containers it still has, and exits.

If ananke is killed with SIGKILL, or the machine runs out of memory and the kernel picks ananke, it cannot do anything. Its containers keep running and keep their VRAM. When ananke starts again, it finds and removes them. Under a supervisor that restarts it, such as systemd, that takes seconds.

Until then, the containers waste memory but do no other harm. ananke checks how much memory the device really has free, so it does not start a service on top of one.

To stop the containers together with ananke even then, something outside has to do it, such as a supervisor that ends the whole cgroup.

## Whose container it is

ananke only removes containers that carry its own label. Each installation has an owner UUID in its database, and puts it on every container it creates. A second ananke on the same machine, or a container that happens to have a similar name, is left alone.

At startup, ananke compares its records with the containers that exist. If it cannot reach the runtime or cannot remove a container, it keeps the record and tries again at the next start.

## Measuring memory

ananke asks the runtime for the container's main process, looks up its cgroup, and counts every process in it. That works for both runtimes and for rootless containers, with nothing to configure.
