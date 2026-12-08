// The contrast harness the token tests share: parses `tokens.css` and
// `theme.css` into declarations, resolves `var()` (with fallback),
// `light-dark()`, and `hsl()` at a given hue, and measures WCAG
// contrast. Pure functions, so the tests state cases, not mechanics.

import { HUE_BAND_BASE, HUE_BAND_SPAN } from "../util.ts";
import themeCss from "./theme.css?raw";
import tokensCss from "./tokens.css?raw";

export type Theme = "light" | "dark";
export type Rgb = readonly [number, number, number];
export type ResolveOpts = {
  /// Overrides `--theme-h` for the hue-driven declarations.
  readonly themeHue?: number;
  /// Overrides `--model-h` on the model-role mapping in `theme.css`.
  readonly modelHue?: number;
};

export const THEMES: readonly Theme[] = ["light", "dark"];

// The band `hashHue` maps instance hues into: [HUE_BAND_BASE, 360) plus
// [0, 11]. The warm band it skips fails the accent targets in at least
// one mode; the sweep in `tokens.test.ts` is the measurement that keeps
// it honest.
export const SWEPT_HUES: readonly number[] = [
  ...range(HUE_BAND_BASE, 360),
  ...(HUE_BAND_BASE + HUE_BAND_SPAN > 360
    ? range(0, (HUE_BAND_BASE + HUE_BAND_SPAN) % 360)
    : []),
];

const declarations = new Map([
  ...parseDeclarations(tokensCss),
  ...parseDeclarations(themeCss),
]);

export function resolveColor(
  name: string,
  theme: Theme,
  opts: ResolveOpts = {},
): Rgb {
  const env = new Map<string, string>();
  if (opts.themeHue !== undefined) env.set("theme-h", String(opts.themeHue));
  if (opts.modelHue !== undefined) env.set("model-h", String(opts.modelHue));
  return parseColor(resolveValue(name, theme, 0, env));
}

export function parseColor(value: string): Rgb {
  const hex = /^#([0-9a-f]{6})$/i.exec(value);
  if (hex?.[1] !== undefined) {
    const n = parseInt(hex[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const hsl = /^hsl\(\s*(-?[\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s*\)$/.exec(value);
  if (hsl?.[1] !== undefined && hsl[2] !== undefined && hsl[3] !== undefined) {
    return hslToRgb(Number(hsl[1]), Number(hsl[2]) / 100, Number(hsl[3]) / 100);
  }
  throw new Error(`cannot parse colour ${value}`);
}

export function contrast(a: Rgb, b: Rgb): number {
  const la = luminance(a);
  const lb = luminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

export function luminance([r, g, b]: Rgb): number {
  const lin = (c: number) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function range(from: number, to: number): number[] {
  return Array.from({ length: to - from }, (_, i) => from + i);
}

function parseDeclarations(css: string): ReadonlyMap<string, string> {
  const withoutComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const map = new Map<string, string>();
  for (const match of withoutComments.matchAll(/--([\w-]+)\s*:\s*([^;]+);/g)) {
    const [, name, value] = match;
    if (name !== undefined && value !== undefined) {
      map.set(name, value.replace(/\s+/g, " ").trim());
    }
  }
  return map;
}

function resolveValue(
  name: string,
  theme: Theme,
  depth: number,
  env: ReadonlyMap<string, string>,
): string {
  const raw = env.get(name) ?? declarations.get(name);
  if (raw === undefined) throw new Error(`unknown token --${name}`);
  if (depth > 10) throw new Error(`token --${name} is circular`);
  const substituted = substituteVars(raw, theme, depth, env);
  return evaluateCalc(pickLightDark(substituted, theme));
}

// Replaces every `var(--name)` and `var(--name, fallback)` in `raw`. The
// fallback is substituted recursively so it can carry its own `var()` —
// the model-role hue's fallback does.
function substituteVars(
  raw: string,
  theme: Theme,
  depth: number,
  env: ReadonlyMap<string, string>,
): string {
  let out = "";
  let i = 0;
  while (i < raw.length) {
    const start = raw.indexOf("var(", i);
    if (start < 0) {
      out += raw.slice(i);
      break;
    }
    out += raw.slice(i, start);
    let parens = 0;
    let end = -1;
    let comma = -1;
    for (let j = start + 4; j < raw.length; j++) {
      const ch = raw[j];
      if (ch === "(") parens++;
      else if (ch === ")") {
        if (parens === 0) {
          end = j;
          break;
        }
        parens--;
      } else if (ch === "," && parens === 0 && comma < 0) comma = j;
    }
    if (end < 0) throw new Error(`malformed var() in: ${raw}`);
    const innerStart = start + 4;
    const inner = raw.slice(innerStart, end);
    const name = (comma >= 0 ? inner.slice(0, comma - innerStart) : inner)
      .trim()
      .replace(/^--/, "");
    const fallback =
      comma >= 0 ? inner.slice(comma - innerStart + 1).trim() : undefined;
    const resolved =
      env.get(name) ??
      (declarations.has(name)
        ? resolveValue(name, theme, depth + 1, env)
        : undefined);
    if (resolved !== undefined) out += resolved;
    else if (fallback !== undefined)
      out += substituteVars(fallback, theme, depth + 1, env);
    else throw new Error(`unknown var --${name}`);
    i = end + 1;
  }
  return out;
}

function pickLightDark(value: string, theme: Theme): string {
  const start = value.indexOf("light-dark(");
  if (start < 0) return value;
  const open = start + "light-dark(".length;
  let depth = 0;
  let comma = -1;
  let end = -1;
  for (let i = open; i < value.length && end < 0; i++) {
    const ch = value[i];
    if (ch === "(") depth++;
    else if (ch === ")" && depth === 0) end = i;
    else if (ch === ")") depth--;
    else if (ch === "," && depth === 0) comma = i;
  }
  if (comma < 0 || end < 0) throw new Error(`malformed light-dark: ${value}`);
  const branch =
    theme === "light" ? value.slice(open, comma) : value.slice(comma + 1, end);
  return pickLightDark(
    value.slice(0, start) + branch.trim() + value.slice(end + 1),
    theme,
  );
}

function evaluateCalc(value: string): string {
  return value
    .replace(
      /calc\(\s*(-?[\d.]+)\s*([+-])\s*(-?[\d.]+)\s*\)/g,
      (_, a: string, op: string, b: string) =>
        String(op === "+" ? Number(a) + Number(b) : Number(a) - Number(b)),
    )
    .replace(/calc\(\s*(-?[\d.]+)\s*\)/g, "$1");
}

function hslToRgb(h: number, s: number, l: number): Rgb {
  // `theme-h - 55` goes negative below 55 degrees, and JS `%` keeps the
  // sign, so normalise before the wheel arithmetic.
  const hue = ((h % 360) + 360) % 360;
  const a = s * Math.min(l, 1 - l);
  const channel = (n: number) => {
    const k = (n + hue / 30) % 12;
    return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1))));
  };
  return [channel(0), channel(8), channel(4)];
}
