import { describe, expect, it } from "vitest";

import {
  HUE_BAND_BASE,
  HUE_BAND_SPAN,
  formatDuration,
  hashHue,
  shortDeviceName,
} from "./util.ts";

describe("shortDeviceName", () => {
  it("drops the vendor and consumer line", () => {
    expect(shortDeviceName("NVIDIA GeForce RTX 4090")).toBe("RTX 4090");
  });

  it("keeps a name with no known prefix", () => {
    expect(shortDeviceName("CPU")).toBe("CPU");
  });
});

describe("formatDuration", () => {
  it.each([
    [0, "0ms"],
    [250, "250ms"],
    [1_500, "1.5s"],
    [30_000, "30s"],
    [59_990, "1m"],
    [90_000, "1m30s"],
    [119_900, "2m"],
    [600_000, "10m"],
    [3_600_000, "1h"],
    [5_400_000, "1h30m"],
    [3_601_000, "1h1s"],
    [86_400_000, "24h"],
  ])("shows %i ms as %s, without units that are zero", (ms, shown) => {
    expect(formatDuration(ms)).toBe(shown);
  });
});

describe("hashHue", () => {
  // Hostnames and model names the mapping has to keep apart. Written as
  // a fixed set because the band-skip mapping can merge adjacent hashes:
  // the promise is per-sample distinctness, not global injectivity.
  const samples = [
    "alice",
    "bob",
    "dave",
    "eve",
    "localhost",
    "192.168.1.10",
    "dev-box",
    "muse-glimmer",
    "qwen",
    "llama",
    "mistral",
    "gpt-oss",
    "phi-4",
  ];

  it("is deterministic and stable across calls", () => {
    const first = hashHue("muse-glimmer");
    expect(hashHue("muse-glimmer")).toBe(first);
    expect(hashHue("muse-glimmer")).toBe(first);
  });

  it("stays inside [0, 360) and inside the safe hue band", () => {
    // The band `hashHue` maps into; the warm band it skips fails the
    // accent contrast targets (styles/tokens.test.ts).
    const bandEnd = (HUE_BAND_BASE + HUE_BAND_SPAN) % 360;
    for (const name of [
      ...samples,
      ...Array.from({ length: 100 }, (_, i) => `name-${i}`),
    ]) {
      const hue = hashHue(name);
      expect(hue).toBeGreaterThanOrEqual(0);
      expect(hue).toBeLessThan(360);
      expect(hue >= HUE_BAND_BASE || hue < bandEnd).toBe(true);
    }
  });

  it("maps distinct sample names to distinct hues", () => {
    const hues = new Set(samples.map(hashHue));
    expect(hues.size).toBe(samples.length);
  });
});
