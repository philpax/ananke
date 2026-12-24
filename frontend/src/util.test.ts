import { describe, expect, it } from "vitest";

import {
  HUE_BAND_BASE,
  HUE_BAND_SPAN,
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
