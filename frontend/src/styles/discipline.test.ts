// The stray-colour audit as a regression test: component sources must
// reach colour only through the tokens in `styles/`. Scans the tree for
// hex literals, Tailwind palette classes, and raw colour functions.
// `eslint-plugin-better-tailwindcss` remains the second line for class
// strings; this covers the rest.

import { describe, expect, it } from "vitest";

// `styles/` is where colours are declared (the glob keys its files
// `./…`, relative to this file), and `test/` holds fixtures; neither is
// component source.
const EXCLUDED_PREFIXES = ["./", "../test/"];

const VIOLATIONS: readonly {
  readonly label: string;
  readonly pattern: RegExp;
}[] = [
  { label: "hex literal", pattern: /#[0-9a-fA-F]{3,8}\b/ },
  {
    label: "Tailwind palette class",
    pattern:
      /\b(?:bg|text|border|ring|fill|stroke|from|via|to|shadow|divide|outline|accent|caret|decoration)-(?:red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose|slate|gray|zinc|neutral|stone|white|black)(?:-(?:50|100|200|300|400|500|600|700|800|900|950))?\b/,
  },
  {
    label: "raw colour function",
    pattern: /\b(?:hsl|hsla|rgb|rgba|oklch|oklab|lab|lch)\(/,
  },
];

// Prose that names a colour function without using one. The exemption is
// scoped to the pattern, so a real stray in the file still fails.
const ALLOW_LIST: readonly {
  readonly file: string;
  readonly pattern: RegExp;
}[] = [
  {
    // The header comment explains the probe technique in terms of the
    // value `getComputedStyle` hands back.
    file: "components/ui/chart/resolveColor.ts",
    pattern: /\brgb\(/,
  },
];

describe("styles discipline", () => {
  const sources = import.meta.glob("../**/*.{ts,tsx}", {
    eager: true,
    query: "?raw",
    import: "default",
  });
  const files = Object.entries(sources).filter(
    ([path]) => !EXCLUDED_PREFIXES.some((prefix) => path.startsWith(prefix)),
  );

  it("scans the component sources", () => {
    // Guards the glob itself: a broken pattern would match nothing and
    // pass vacuously.
    expect(files.length).toBeGreaterThan(50);
  });

  it("no source carries a hex literal, palette class, or raw colour function", () => {
    const strays: string[] = [];
    for (const [path, source] of files) {
      const rel = path.replace(/^\.\.\//, "");
      const lines = source.split("\n");
      lines.forEach((line, i) => {
        for (const { label, pattern } of VIOLATIONS) {
          const match = pattern.exec(line);
          if (match === null) continue;
          if (ALLOW_LIST.some((a) => a.file === rel && a.pattern.test(line))) {
            continue;
          }
          strays.push(`${rel}:${i + 1}: ${label} ${match[0]}`);
        }
      });
    }
    expect(strays).toEqual([]);
  });
});
