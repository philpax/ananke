import { describe, expect, it } from "vitest";

import type {
  DaemonEvent,
  ServiceFailureEntry,
  ServiceRestartEntry,
} from "../../api/client.ts";
import {
  eventTone,
  eventsInRange,
  mergeStored,
  toggleType,
  type EventType,
  type StoredEvents,
} from "./eventLog.ts";

const started: DaemonEvent = {
  type: "state_changed",
  service: "a",
  from: "starting",
  to: "running",
  at_ms: 20,
};
const reloaded: DaemonEvent = {
  type: "config_reloaded",
  changed_services: ["a"],
  at_ms: 30,
};
const restartedLive: DaemonEvent = {
  type: "auto_restarted",
  service: "a",
  trigger: "error_rate",
  detail: "6 of 10 failed",
  at_ms: 40,
};

function restart(
  service: string,
  at_ms: number,
  trigger = "error_rate",
): ServiceRestartEntry {
  return { service, at_ms, trigger, detail: "stored" };
}

const failedLive: DaemonEvent = {
  type: "start_failed",
  service: "a",
  kind: "health_timeout",
  message: "live",
  at_ms: 50,
};

function failure(
  service: string,
  at_ms: number,
  kind: ServiceFailureEntry["kind"] = "health_timeout",
): ServiceFailureEntry {
  return { service, at_ms, kind, message: "stored" };
}

function stored(extra: Partial<StoredEvents>): StoredEvents {
  return { restarts: [], failures: [], ...extra };
}

const ALL: ReadonlySet<EventType> = new Set();

describe("mergeStored", () => {
  it("adds stored restarts the live history does not hold", () => {
    const merged = mergeStored(
      [started],
      stored({ restarts: [restart("a", 5)] }),
    );
    expect(merged).toHaveLength(2);
    expect(merged[1]).toMatchObject({ type: "auto_restarted", at_ms: 5 });
  });

  it("keeps one copy of a restart both sources hold", () => {
    const merged = mergeStored(
      [restartedLive],
      stored({ restarts: [restart("a", 40)] }),
    );
    expect(merged).toEqual([restartedLive]);
  });

  it("tells apart restarts of different services at the same instant", () => {
    const merged = mergeStored(
      [restartedLive],
      stored({ restarts: [restart("b", 40)] }),
    );
    expect(merged).toHaveLength(2);
  });

  it("adds stored failed starts, and keeps one copy of those held twice", () => {
    const merged = mergeStored(
      [failedLive],
      stored({ failures: [failure("a", 5), failure("a", 50)] }),
    );
    expect(merged).toEqual([
      failedLive,
      { type: "start_failed", ...failure("a", 5) },
    ]);
  });

  it("leaves out failures that the live feed reports as state changes", () => {
    const merged = mergeStored(
      [],
      stored({
        failures: [
          failure("a", 5, "crashed"),
          failure("a", 6, "auto_restart_loop"),
        ],
      }),
    );
    expect(merged).toEqual([]);
  });
});

describe("eventsInRange", () => {
  const history = [started, reloaded, restartedLive];

  it("orders newest first", () => {
    const rows = eventsInRange(
      history,
      stored({ restarts: [restart("b", 25)] }),
      0,
      100,
      ALL,
    );
    expect(rows.map((e) => e.at_ms)).toEqual([40, 30, 25, 20]);
  });

  it("keeps only the range, inclusive at both ends", () => {
    const rows = eventsInRange(
      history,
      stored({ restarts: [restart("b", 5)] }),
      20,
      30,
      ALL,
    );
    expect(rows.map((e) => e.at_ms)).toEqual([30, 20]);
  });

  it("filters to every selected type", () => {
    const types = new Set<EventType>(["state_changed", "auto_restarted"]);
    const rows = eventsInRange(
      history,
      stored({ restarts: [restart("b", 25)] }),
      0,
      100,
      types,
    );
    expect(rows.map((e) => e.type)).toEqual([
      "auto_restarted",
      "auto_restarted",
      "state_changed",
    ]);
  });

  it("shows every type when none is selected", () => {
    expect(eventsInRange(history, stored({}), 0, 100, ALL)).toHaveLength(3);
  });
});

describe("toggleType", () => {
  it("adds and removes without touching the original", () => {
    const one = new Set<EventType>(["state_changed"]);
    const two = toggleType(one, "config_reloaded");
    expect([...two]).toEqual(["state_changed", "config_reloaded"]);
    expect([...toggleType(two, "state_changed")]).toEqual(["config_reloaded"]);
    expect([...one]).toEqual(["state_changed"]);
  });
});

describe("eventTone", () => {
  it("takes a state change's tone from the state it entered", () => {
    expect(eventTone(started)).toBe("ok");
    expect(eventTone({ ...started, to: "failed" })).toBe("danger");
    expect(
      eventTone({
        ...started,
        to: "disabled",
        disabled_reason: "user_disabled",
      }),
    ).toBe("neutral");
  });

  it("marks what the daemon corrected on its own", () => {
    expect(eventTone(restartedLive)).toBe("warn");
    expect(eventTone(reloaded)).toBe("neutral");
  });

  it("marks a failed start as a problem", () => {
    expect(
      eventTone({
        type: "start_failed",
        service: "qwen",
        kind: "oom",
        message: "OOM kill",
        at_ms: 1,
      }),
    ).toBe("danger");
  });
});
