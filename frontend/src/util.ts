// Formatting helpers shared across the views. All user-facing
// formatting goes through here so units, precision, and rounding stay
// consistent.

export function formatBytes(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${n} B`;
}

export function formatBytesShort(n: number): string {
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(1)}G`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(0)}M`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)}K`;
  return `${n}`;
}

export function formatParameterCount(n: number): string {
  const fmt = (value: number, suffix: string) =>
    `${value < 100 ? value.toFixed(1) : Math.round(value)}${suffix}`;
  if (n >= 1e12) return fmt(n / 1e12, "T");
  if (n >= 1e9) return fmt(n / 1e9, "B");
  if (n >= 1e6) return fmt(n / 1e6, "M");
  if (n >= 1e3) return fmt(n / 1e3, "K");
  return `${n}`;
}

/// Drops the vendor and consumer-line prefix: "NVIDIA GeForce RTX 4090"
/// becomes "RTX 4090".
export function shortDeviceName(name: string): string {
  return name.replace(/^NVIDIA\s+(?:GeForce\s+)?/, "").trim() || name;
}

/// A duration in the units it needs and no others: "1h", "1h30m", "1.5s".
/// Fractions are only for less than a minute.
export function formatDuration(ms: number): string {
  if (ms < 1) return "0ms";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const tenths = Math.round(ms / 100) / 10;
  if (tenths < 60) return `${tenths}s`;
  const s = Math.round(ms / 1000);
  const units = [
    [Math.floor(s / 3600), "h"],
    [Math.floor(s / 60) % 60, "m"],
    [s % 60, "s"],
  ] as const;
  return units.map(([n, unit]) => (n > 0 ? `${n}${unit}` : "")).join("");
}

export function formatTimestamp(ms: number): string {
  return new Date(ms).toLocaleString();
}

/// How long ago `ms` was. Hand in a `now` that ticks, such as
/// `useSteppedNow`'s, for an age that is on show for long: without one, the
/// React Compiler sees nothing that changes and keeps the first answer.
export function relativeTime(ms: number, now = Date.now()): string {
  // Whole seconds on both sides, because a ticking clock has no others. It is
  // also a moment behind what has only just happened.
  const age = Math.max(0, Math.floor(now / 1000) - Math.floor(ms / 1000));
  if (age < 60) return `${age}s ago`;
  if (age < 3_600) return `${Math.floor(age / 60)}m ago`;
  if (age < 86_400) return `${Math.floor(age / 3_600)}h ago`;
  return `${Math.floor(age / 86_400)}d ago`;
}

export function formatTokenRate(tokensPerSecond: number): string {
  if (tokensPerSecond < 1) return tokensPerSecond.toFixed(2);
  if (tokensPerSecond < 100) return tokensPerSecond.toFixed(1);
  return Math.round(tokensPerSecond).toString();
}

// Construct the OpenAI API base URL from the daemon's `openai_listen`
// address (e.g. "0.0.0.0:7070"). Uses the browser's hostname (not
// 0.0.0.0) with the port from the listen address. CORS is enabled on
// the daemon, so cross-origin requests work.
export function openaiBaseUrlFromListen(listen: string | undefined): string {
  const parts = (listen ?? "0.0.0.0:7070").split(":");
  const port = parts[parts.length - 1];
  return `http://${window.location.hostname}:${port}`;
}

// Preprocess time-series data so the line drops to 0 during gaps in
// activity. When consecutive datapoints are more than the gap threshold
// apart (derived from the data's cadence unless `gapSec` is given),
// inserts a zero just after the earlier point and another just before
// the later one, creating a sharp drop and rise instead of a long
// interpolation. Also pads the chart edges: if the first or last point
// is far from xMin / xMax, inserts zero-points at the boundary so the
// line starts and ends at 0.
//
// This naturally handles three edge cases without special-casing:
//   - No data: returns a flat 0 line across [xMin, xMax].
//   - One datapoint: returns 0 → value → 0 (a visible spike).
//   - Multiple clusters: each cluster gets sharp 0 edges.
//
// The epsilon (`epsSec`) is a small time delta so the drop/rise reads
// as a near-vertical edge rather than a gradual slope. All value
// series share the same timestamps; existing nulls are preserved.
export function zeroFillGaps(
  data: (number | null)[][],
  xMin: number,
  xMax: number,
  gapSec?: number,
  epsSec = 1,
): (number | null)[][] {
  if (data.length === 0) return [[], []];

  const ts = data[0] as number[];
  const valueSeries = data.slice(1);

  // Derive the gap threshold from the data's own cadence unless overridden:
  // a "gap" is more than 1.5x the median spacing between points. This keeps a
  // run of evenly-spaced buckets connected at any resolution. A fixed
  // threshold cannot: a 15-minute one treats every point in the 24h view
  // (30m buckets) as a gap and drops to zero between them, rendering
  // continuous traffic as a series of spikes.
  const threshold = gapSec ?? medianGapThreshold(ts);

  // No timestamps — flat 0 line across the full range.
  if (ts.length === 0) {
    const result: (number | null)[][] = [[xMin, xMax]];
    for (let s = 0; s < valueSeries.length; s++) {
      result.push([0, 0]);
    }
    return result;
  }

  const outTs: number[] = [];
  const outVals: (number | null)[][] = valueSeries.map(() => []);

  const pushZero = () => {
    for (let s = 0; s < outVals.length; s++) outVals[s].push(0);
  };

  const pushPoint = (i: number) => {
    for (let s = 0; s < valueSeries.length; s++) {
      outVals[s].push(valueSeries[s][i] ?? null);
    }
  };

  // Leading edge: pad from xMin to just before the first point.
  if (ts[0]! - xMin > threshold) {
    outTs.push(xMin, ts[0]! - epsSec);
    pushZero();
    pushZero();
  }

  for (let i = 0; i < ts.length; i++) {
    // Gap between consecutive points — drop to 0 and back up.
    if (i > 0 && ts[i]! - ts[i - 1]! > threshold) {
      outTs.push(ts[i - 1]! + epsSec);
      pushZero();
      outTs.push(ts[i]! - epsSec);
      pushZero();
    }
    outTs.push(ts[i]!);
    pushPoint(i);
  }

  // Trailing edge: pad from just after the last point to xMax.
  const last = ts[ts.length - 1]!;
  if (xMax - last > threshold) {
    outTs.push(last + epsSec, xMax);
    pushZero();
    pushZero();
  }

  return [outTs, ...outVals];
}

// Gap threshold (seconds) derived from a series' own point spacing: 1.5x the
// median interval between consecutive points, so evenly-spaced buckets never
// register as gaps while genuinely missing spans still do. Falls back to
// 15 minutes when there are too few points to estimate a cadence.
function medianGapThreshold(ts: number[]): number {
  if (ts.length < 2) return 900;
  const diffs: number[] = [];
  for (let i = 1; i < ts.length; i++) diffs.push(ts[i]! - ts[i - 1]!);
  diffs.sort((a, b) => a - b);
  const mid = Math.floor(diffs.length / 2);
  const median =
    diffs.length % 2 === 1 ? diffs[mid]! : (diffs[mid - 1]! + diffs[mid]!) / 2;
  return median * 1.5;
}

// Pick a metrics bucket size for a window span so charts keep a
// readable point density (~30-70 points) at any range, including the
// 5m preset and arbitrary custom ranges. The backend accepts any
// duration string here.
export function bucketFor(spanMs: number): BucketSize {
  if (spanMs <= 5 * 60_000) return "10s";
  if (spanMs <= 3_600_000) return "1m";
  if (spanMs <= 6 * 3_600_000) return "5m";
  if (spanMs <= 24 * 3_600_000) return "30m";
  return "2h";
}

// Millisecond widths of the bucket strings `bucketFor` produces, for
// client-side binning of sparse event streams (e.g. restarts) to the
// same grid the bucketed metrics use. Keyed by the literal union rather
// than `string` so a bucket added to `bucketFor` without a width here is
// a compile error — the alternative is a silent fallback that misaligns
// the client-side bins against the backend's grid.
const BUCKET_MS = {
  "10s": 10_000,
  "1m": 60_000,
  "5m": 300_000,
  "30m": 1_800_000,
  "2h": 7_200_000,
} as const satisfies Readonly<Record<string, number>>;

export type BucketSize = keyof typeof BUCKET_MS;

export function bucketMsOf(bucket: BucketSize): number {
  return BUCKET_MS[bucket];
}

// The hue band instance hues are mapped into: [HUE_BAND_BASE, 360) plus
// [0, 11]. The warm band 12..212 fails at least one accent contrast
// target in at least one mode (measured by the sweep in
// styles/tokens.test.ts), and the accent lightness is retuned so the
// magenta dip at 300..302 passes too. The gap is invisible across
// instances: none can land in it.
export const HUE_BAND_BASE = 213;
export const HUE_BAND_SPAN = 159;

// FNV-1a 32-bit over the name's UTF-8 bytes, mapped into the hue band.
// The canonical hue source: instance hues hash the hostname (the inline
// script in index.html carries a copy of the mapping, and boot.test.ts
// keeps the two in step), model hues hash the model name.
export function hashHue(name: string): number {
  let hash = 0x811c9dc5;
  for (const byte of new TextEncoder().encode(name)) {
    hash ^= byte;
    hash = Math.imul(hash, 0x01000193);
  }
  return (HUE_BAND_BASE + ((hash >>> 0) % HUE_BAND_SPAN)) % 360;
}
