# Eviction, priorities, and lifecycles

ananke lets you configure more services than fit in memory at once. When a service has to start and there is no room for it, ananke stops others until there is. This page explains which ones, and why.

## Lifecycles

An `on_demand` service, the default, starts when a request for it arrives and stops after its `idle_timeout`.

A `persistent` service starts within a few seconds of the daemon and has no idle timeout. If it is evicted, ananke starts it again once no on-demand service is loaded. It checks every 5 seconds. Persistent does not mean immovable: the rules below decide when it can be evicted.

## Who can be evicted

Two things matter: whether the loaded service is idle, and how its `priority` compares with that of the service that needs the room. The priority is a number from 0 to 255, and the default is 50.

| The service that needs room has | An idle service can be evicted | A busy service can be evicted |
| --- | --- | --- |
| a higher priority | Yes | Yes |
| the same or a lower priority | Yes, unless it is persistent and the other is on-demand | No |

A service is busy while it has a request in flight, and while it is still starting. It is idle as soon as its last request ends.

So priority protects a service that is working, not one that is merely loaded. An idle on-demand model gives way to anything, because loading it again costs only time. A persistent service is one you have asked to keep loaded, so an ordinary on-demand request does not displace it. To allow that, give the on-demand service a higher priority.

Do not make two services persistent if they do not fit together. Each can evict the other while it is idle, and ananke keeps starting both, so they replace each other every few seconds.

## Which ones go first

ananke normally takes the least recently used service first, and adds others until the new one fits. It prefers stopping two forgotten models to stopping the one you just used.

A service whose memory is fixed to a device in advance is handled differently. This applies to a `llama-cpp` service with a `placement_override`, and to a `command` service that reserves host memory. ananke then takes idle services before busy ones, then the lowest priority, then the smallest.

Nothing is stopped unless the new service will fit afterwards.

## What eviction does to requests

An evicted service gets no new requests, and finishes those it has. ananke waits for them for up to `max_request_duration`, then for `drain_timeout`, and for up to `extended_stream_drain` if any are left. Then it sends SIGTERM, and SIGKILL after `stop_grace`. An idle service gets SIGTERM at once. The next request for the evicted service starts it again.

## When eviction is not enough

If evicting everything it may evict would not make enough room, a start usually fails at once with `insufficient_capacity`. It waits in two cases:

- **Nothing can be evicted, and a busy service has the same priority.** That service can usually be evicted once it is idle. If it is still busy after 10 seconds, the start fails with `service_blocked`, which names it.
- **A service of the same or a lower priority is itself evicting others**, and stopping it as well would make enough room. The time this takes does not count towards the 10 seconds.

The first case is narrower than it looks. ananke does not wait for a busy service with a higher priority, although it could be evicted once idle. And if anything can be evicted, there is no wait, even if it is too small to help. With an idle embedding model loaded beside a busy chat model, a start that needs the chat model's memory fails at once.

A service whose memory is fixed to a device in advance is again different. It waits for a busy service of the same priority whatever else is loaded.

## What counts as free

ananke keeps a reservation for each service on each device. It takes the smaller of two figures: what the device reports as free, and its size less all the reservations. The first notices programs that ananke does not manage. The second allows for models that are still loading and have not yet taken what they will need. The amounts set aside under [`[devices]`](../reference/configuration.md#devices) are then subtracted.

[The memory model](memory-model.md) explains where the size of a reservation comes from.

## Dynamic services

Some programs, such as ComfyUI, use little memory until they work and a lot when they do. A `command` service with a [dynamic allocation](../reference/command.md#allocation) reserves its minimum at first. Every 2 seconds, ananke moves the reservation to match the most the service used recently, within its limits.

That changes the rules in three ways:

- **It always counts as idle.** Programs like this often hold a connection open for their web page, which would otherwise make them busy forever. The service can therefore be evicted in the middle of a job.
- **It cannot exceed its maximum for long.** If it uses more than 110% of `max_reserve_gb` for 30 seconds, ananke stops it.
- **It can push others out as it grows.** When the reservations on its GPU no longer fit, the service with the lower priority is stopped. With equal priorities, a persistent service stays and an on-demand one goes, and if the lifecycles are equal too, the dynamic service goes.

The last two do not wait for requests: the service gets SIGTERM, and SIGKILL 5 seconds later.
