import { describe, expect, it } from "vitest";

import type {
  DisableReason,
  FailureKind,
  ServiceStateKind,
} from "../../../api/client.ts";
import en from "../../../locales/en/translation.json";
import type { Tone } from "../tone.ts";
import {
  failureLabelKey,
  needsAttention,
  reasonLabelKey,
  stateLabelKey,
  stateTone,
} from "./stateTone.ts";

describe("stateTone", () => {
  it.each<[ServiceStateKind, Tone]>([
    ["running", "ok"],
    ["starting", "warn"],
    ["draining", "warn"],
    ["failed", "danger"],
    ["idle", "neutral"],
    ["stopped", "neutral"],
    ["evicted", "neutral"],
    ["unknown", "neutral"],
    ["disabled", "neutral"],
  ])("%s is %s", (state, tone) => {
    expect(stateTone(state)).toBe(tone);
  });

  it.each<[DisableReason, Tone]>([
    ["user_disabled", "neutral"],
    ["launch_failed", "danger"],
    ["health_timeout", "danger"],
    ["oom", "danger"],
    ["auto_restart_loop", "danger"],
  ])("disabled for %s is %s", (reason, tone) => {
    expect(stateTone("disabled", reason)).toBe(tone);
  });
});

describe("needsAttention", () => {
  it("counts failed and fault-disabled services", () => {
    expect(needsAttention({ state: "failed" })).toBe(true);
    expect(
      needsAttention({ state: "disabled", disabled_reason: "health_timeout" }),
    ).toBe(true);
    expect(
      needsAttention({ state: "disabled", disabled_reason: "user_disabled" }),
    ).toBe(false);
    expect(needsAttention({ state: "running" })).toBe(false);
  });
});

describe("label keys", () => {
  it("name the state, the reason, and the failure", () => {
    expect(stateLabelKey("running")).toBe("services.states.running");
    expect(reasonLabelKey("oom")).toBe("services.disabledReasons.oom");
    expect(failureLabelKey("oom")).toBe("services.failureKinds.oom");
  });

  it("cover every kind of failure", () => {
    // A `Record`, so that a new kind is a compile error here.
    const kinds: Readonly<Record<FailureKind, true>> = {
      plan_failed: true,
      launch_failed: true,
      exited_early: true,
      health_timeout: true,
      oom: true,
      crashed: true,
      exit_unconfirmed: true,
      auto_restart_loop: true,
    };
    expect(Object.keys(en.services.failureKinds).sort()).toEqual(
      Object.keys(kinds).sort(),
    );
  });
});
