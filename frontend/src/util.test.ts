import { describe, expect, it } from "vitest";

import { shortDeviceName } from "./util.ts";

describe("shortDeviceName", () => {
  it("drops the vendor and consumer line", () => {
    expect(shortDeviceName("NVIDIA GeForce RTX 4090")).toBe("RTX 4090");
  });

  it("keeps a name with no known prefix", () => {
    expect(shortDeviceName("CPU")).toBe("CPU");
  });
});
