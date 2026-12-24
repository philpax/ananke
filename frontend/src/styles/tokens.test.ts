// Holds the WCAG contrast targets for the design tokens in both themes,
// at the declared hue and across every hue an instance can be given.
// The parsing and measuring mechanics live in `contrast.ts`, so a
// changed value is checked where it is written.

import { describe, expect, it } from "vitest";

import {
  contrast,
  luminance,
  parseColor,
  resolveColor,
  SWEPT_HUES,
  THEMES,
} from "./contrast.ts";

const HIERARCHY_STEPS = [
  ["tone-nav", "tone-list"],
  ["tone-list", "tone-detail"],
  ["tone-detail", "tone-panel-head"],
  ["tone-panel-head", "tone-panel"],
] as const;

describe("token contrast", () => {
  const cases: readonly (readonly [
    string,
    readonly string[],
    readonly string[],
    number,
  ])[] = [
    [
      "strong text",
      ["text", "text-body"],
      [
        "tone-canvas",
        "tone-surface",
        "tone-hero",
        "tone-raised",
        "tone-device",
        "tone-nav",
        "tone-list",
        "tone-detail",
        "tone-panel-head",
        "tone-panel",
      ],
      7,
    ],
    [
      "soft text",
      ["text-soft"],
      [
        "tone-canvas",
        "tone-surface",
        "tone-hero",
        "tone-raised",
        "tone-list",
        "tone-detail",
        "tone-panel-head",
        "tone-panel",
      ],
      7,
    ],
    ["soft chrome text", ["text-soft"], ["tone-device", "tone-nav"], 4.5],
    [
      "muted text",
      ["text-muted"],
      [
        "tone-canvas",
        "tone-surface",
        "tone-raised",
        "tone-selected-soft",
        "tone-list",
        "tone-detail",
        "tone-panel-head",
        "tone-panel",
      ],
      4.5,
    ],
    ["faint text", ["text-faint"], ["tone-surface"], 3],
    [
      "accent",
      ["accent"],
      ["tone-surface", "tone-canvas", "tone-hero", "tone-device"],
      4.5,
    ],
    ["text on selected", ["accent-text"], ["tone-selected"], 7],
    ["text on accent", ["text-on-accent"], ["accent-strong"], 4.5],
    ["ok", ["status-ok"], ["status-ok-bg", "tone-surface"], 4.5],
    ["warn", ["status-warn"], ["status-warn-bg", "tone-surface"], 4.5],
    ["danger", ["status-danger"], ["status-danger-bg", "tone-surface"], 4.5],
    ["modality", ["chip-vision", "chip-embedding"], ["tone-surface"], 4.5],
    [
      "series",
      ["series-1", "series-2", "series-3", "series-4", "series-5"],
      ["tone-surface"],
      3,
    ],
    [
      "focus ring",
      ["accent"],
      ["tone-surface", "tone-canvas", "tone-hero", "tone-device", "tone-nav"],
      3,
    ],
    ["input boundary", ["line-control"], ["tone-canvas", "tone-surface"], 3],
  ];

  for (const theme of THEMES) {
    for (const [label, fgs, bgs, min] of cases) {
      for (const fg of fgs) {
        for (const bg of bgs) {
          it(`${theme}: ${label} ${fg} on ${bg} is at least ${min}:1`, () => {
            const ratio = contrast(
              resolveColor(fg, theme),
              resolveColor(bg, theme),
            );
            expect(ratio).toBeGreaterThanOrEqual(min);
          });
        }
      }
    }
  }
});

describe("hue sweep", () => {
  // The hue-driven pairs, re-checked at every hue an instance can be
  // given, over both paths the hue can arrive by: the theme hue (the
  // model-role tokens then run the `--theme-h - 55` fallback) and the
  // per-message `--model-h` override. The role borders are a grouping
  // cue rather than a required boundary, so their floor is what the
  // design delivers at the band's edges, not 3:1; the rest are the WCAG
  // targets.
  const cases: readonly (readonly [
    string,
    readonly string[],
    readonly string[],
    number,
    readonly ("theme" | "model")[],
  ])[] = [
    [
      "accent on surfaces",
      ["accent"],
      ["tone-surface", "tone-canvas", "tone-hero", "tone-device"],
      4.5,
      ["theme"],
    ],
    ["text on accent", ["text-on-accent"], ["accent-strong"], 4.5, ["theme"]],
    [
      "accent-text on selected",
      ["accent-text"],
      ["tone-selected"],
      7,
      ["theme"],
    ],
    ["series-1 on surface", ["series-1"], ["tone-surface"], 3, ["theme"]],
    [
      "focus ring",
      ["accent"],
      ["tone-surface", "tone-canvas", "tone-hero", "tone-device", "tone-nav"],
      3,
      ["theme"],
    ],
    [
      "line-hover",
      ["line-hover"],
      ["tone-surface", "tone-canvas"],
      3,
      ["theme"],
    ],
    [
      "message text on user surface",
      ["text-body"],
      ["role-user-surface"],
      4.5,
      ["theme"],
    ],
    [
      "message text on model surface",
      ["text-body"],
      ["color-model"],
      4.5,
      ["theme", "model"],
    ],
    [
      "user border on surface",
      ["role-user-line"],
      ["role-user-surface"],
      1.5,
      ["theme"],
    ],
    [
      "user border on raised",
      ["role-user-line"],
      ["role-user-raised"],
      1.3,
      ["theme"],
    ],
    [
      "model border on surface",
      ["color-model-line"],
      ["color-model"],
      1.4,
      ["theme", "model"],
    ],
    [
      "model border on raised",
      ["color-model-line"],
      ["color-model-raised"],
      1.3,
      ["theme", "model"],
    ],
    [
      "model accent on surface",
      ["color-model-accent"],
      ["color-model"],
      3,
      ["theme", "model"],
    ],
  ];

  for (const theme of THEMES) {
    for (const [label, fgs, bgs, min, paths] of cases) {
      for (const path of paths) {
        it(`${theme}: ${label} holds across the ${path} hue band`, () => {
          for (const hue of SWEPT_HUES) {
            const opts =
              path === "theme" ? { themeHue: hue } : { modelHue: hue };
            for (const fg of fgs) {
              for (const bg of bgs) {
                const ratio = contrast(
                  resolveColor(fg, theme, opts),
                  resolveColor(bg, theme, opts),
                );
                expect(
                  ratio,
                  `${fg} on ${bg} at hue ${hue}`,
                ).toBeGreaterThanOrEqual(min);
              }
            }
          }
        });
      }
    }
  }
});

describe("surface hierarchy", () => {
  for (const theme of THEMES) {
    for (const [outer, inner] of HIERARCHY_STEPS) {
      it(`${theme}: ${inner} steps away from ${outer}`, () => {
        const outerLightness = luminance(resolveColor(outer, theme));
        const innerLightness = luminance(resolveColor(inner, theme));
        if (theme === "dark") {
          expect(innerLightness).toBeLessThan(outerLightness);
        } else {
          expect(innerLightness).toBeGreaterThan(outerLightness);
        }
      });
    }
  }
});

describe("token parsing", () => {
  it("picks the matching side of light-dark()", () => {
    expect(resolveColor("tone-canvas", "light")).toEqual([240, 241, 245]);
    expect(resolveColor("tone-canvas", "dark")).toEqual([16, 17, 20]);
  });

  it("resolves a var() fallback", () => {
    // The declared hue 269 sits 55 degrees from the model side.
    expect(resolveColor("color-model", "light")).toEqual(
      parseColor("hsl(214 40% 97%)"),
    );
  });

  it("lets a --model-h override flow through the mapped model colours", () => {
    const opts = { modelHue: 320 };
    expect(resolveColor("color-model", "light", opts)).toEqual(
      parseColor("hsl(320 40% 97%)"),
    );
    expect(resolveColor("color-model", "dark", opts)).toEqual(
      parseColor("hsl(320 30% 11%)"),
    );
    expect(resolveColor("color-model-accent", "dark", opts)).toEqual(
      parseColor("hsl(320 38% 54%)"),
    );
  });

  it("normalises the negative hue the fallback produces below 55 degrees", () => {
    // The band includes 0..11, where `theme-h - 55` goes negative.
    expect(resolveColor("color-model", "light", { themeHue: 0 })).toEqual(
      parseColor("hsl(305 40% 97%)"),
    );
  });
});
