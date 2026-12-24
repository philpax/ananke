import { describe, expect, it } from "vitest";

import { parseDeviceId } from "./deviceId.ts";

describe("parseDeviceId", () => {
  it("reads host memory as the cpu kind", () => {
    expect(parseDeviceId("cpu")).toEqual({ kind: "cpu" });
  });

  it("reads a gpu slot with its index", () => {
    expect(parseDeviceId("gpu:0")).toEqual({ kind: "gpu", index: 0 });
    expect(parseDeviceId("gpu:12")).toEqual({ kind: "gpu", index: 12 });
  });

  it("rejects anything the engine does not emit", () => {
    expect(parseDeviceId("")).toBeUndefined();
    expect(parseDeviceId("gpu:")).toBeUndefined();
    expect(parseDeviceId("gpu:abc")).toBeUndefined();
    expect(parseDeviceId("gpu:1.5")).toBeUndefined();
    expect(parseDeviceId("ram")).toBeUndefined();
  });
});
