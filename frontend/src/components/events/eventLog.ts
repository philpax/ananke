// The events view's rows: the live event history merged with the persisted
// restarts and failed starts, filtered to the shared time range and the chosen types, and
// how each row is toned. Pure, so the merging and filtering are testable
// without a render.

import type {
  DaemonEvent,
  ServiceFailureEntry,
  ServiceRestartEntry,
} from "../../api/client.ts";
import { isStartFailure } from "../../api/failures.ts";
import type { Tone } from "../ui/tone.ts";
import { stateTone } from "../ui/status/stateTone.ts";

export type EventType = DaemonEvent["type"];

export const EVENT_TYPES = [
  "state_changed",
  "allocation_changed",
  "config_reloaded",
  "estimator_drift",
  "auto_restarted",
  "start_failed",
  "reservation_placed",
  "reservation_removed",
] as const satisfies readonly EventType[];

/// What the daemon keeps of its events beyond its in-memory window.
export type StoredEvents = {
  readonly restarts: readonly ServiceRestartEntry[];
  readonly failures: readonly ServiceFailureEntry[];
};

/// The live history plus every persisted restart and failed start it does not
/// already hold. Those reach back past the daemon's in-memory window, so an
/// old range still shows why a service was restarted or did not start. Order
/// is not kept.
export function mergeStored(
  events: readonly DaemonEvent[],
  { restarts, failures }: StoredEvents,
): DaemonEvent[] {
  const merged = [...events];
  const seen = new Set(
    events.flatMap((e) => {
      switch (e.type) {
        case "auto_restarted":
          return [storedKey(e.service, e.at_ms, e.trigger)];
        case "start_failed":
          return [storedKey(e.service, e.at_ms, e.kind)];
        default:
          return [];
      }
    }),
  );
  for (const r of restarts) {
    const key = storedKey(r.service, r.at_ms, r.trigger);
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push({
      type: "auto_restarted",
      service: r.service,
      trigger: r.trigger,
      detail: r.detail,
      at_ms: r.at_ms,
    });
  }
  for (const f of failures) {
    if (!isStartFailure(f.kind)) continue;
    const key = storedKey(f.service, f.at_ms, f.kind);
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push({ type: "start_failed", ...f });
  }
  return merged;
}

/// The rows for `[since, until]`, newest first. An empty `types` set means
/// no type filter, so clearing every toggle never hides everything.
export function eventsInRange(
  events: readonly DaemonEvent[],
  stored: StoredEvents,
  since: number,
  until: number,
  types: ReadonlySet<EventType>,
): DaemonEvent[] {
  return mergeStored(events, stored)
    .filter(
      (e) =>
        e.at_ms >= since &&
        e.at_ms <= until &&
        (types.size === 0 || types.has(e.type)),
    )
    .sort((a, b) => b.at_ms - a.at_ms);
}

/// `types` with `type` toggled in or out.
export function toggleType(
  types: ReadonlySet<EventType>,
  type: EventType,
): ReadonlySet<EventType> {
  const next = new Set(types);
  if (next.has(type)) next.delete(type);
  else next.add(type);
  return next;
}

/// How alarming an event is. A state change takes the tone of the state it
/// entered, so a failure reads as one; drift and auto-restarts mean the
/// daemon corrected something on its own.
export function eventTone(event: DaemonEvent): Tone {
  switch (event.type) {
    case "state_changed":
      return stateTone(event.to, event.disabled_reason);
    case "estimator_drift":
    case "auto_restarted":
      return "warn";
    case "start_failed":
      return "danger";
    case "allocation_changed":
    case "config_reloaded":
    case "reservation_placed":
    case "reservation_removed":
      return "neutral";
    default: {
      const unreachable: never = event;
      return unreachable;
    }
  }
}

/// The one service an event is about, or `null` for a fleet-wide one.
export function eventService(event: DaemonEvent): string | null {
  return "service" in event ? event.service : null;
}

/// The `events.types.*` key for a type.
export function eventTypeLabelKey(type: EventType): string {
  return `events.types.${type}`;
}

function storedKey(service: string, atMs: number, cause: string): string {
  return `${service}:${atMs}:${cause}`;
}
