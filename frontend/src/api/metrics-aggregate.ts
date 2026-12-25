// Shared metric bucket aggregation. Used by both the stats view
// (MetricsView) and the per-service metrics section (ServiceDetailView).

import type {
  MetricBucketResponse,
  ServiceFailureEntry,
  ServiceRestartEntry,
} from "./client.ts";
import { isStartFailure } from "./failures.ts";

export type AggregatedBucket = {
  ts: number;
  requestCount: number;
  promptTokens: number;
  completionTokens: number;
  errorCount: number;
  totalDurationMs: number;
  timedRequests: number;
  totalWeightedOutputTps: number;
  outputTpsRequests: number;
  totalWeightedInputTps: number;
  inputTpsRequests: number;
  totalWeightedEffectiveTps: number;
  effectiveTpsRequests: number;
};

function accumulate(ex: AggregatedBucket, b: MetricBucketResponse): void {
  const add = newBucket(b);
  ex.requestCount += add.requestCount;
  ex.promptTokens += add.promptTokens;
  ex.completionTokens += add.completionTokens;
  ex.errorCount += add.errorCount;
  ex.totalDurationMs += add.totalDurationMs;
  ex.timedRequests += add.timedRequests;
  ex.totalWeightedOutputTps += add.totalWeightedOutputTps;
  ex.outputTpsRequests += add.outputTpsRequests;
  ex.totalWeightedInputTps += add.totalWeightedInputTps;
  ex.inputTpsRequests += add.inputTpsRequests;
  ex.totalWeightedEffectiveTps += add.totalWeightedEffectiveTps;
  ex.effectiveTpsRequests += add.effectiveTpsRequests;
}

/// A rejected request has no latency and produced no tokens, so the averages
/// are weighted by the requests that the service answered.
function newBucket(b: MetricBucketResponse): AggregatedBucket {
  const answered = b.request_count - (b.rejected_count ?? 0);
  const total = (average: number | null | undefined) =>
    average != null ? average * answered : 0;
  const counted = (average: number | null | undefined) =>
    average != null ? answered : 0;
  return {
    ts: Math.floor(b.bucket_start / 1000),
    requestCount: b.request_count,
    promptTokens: b.prompt_tokens,
    completionTokens: b.completion_tokens,
    errorCount: b.error_count,
    totalDurationMs: total(b.avg_duration_ms),
    timedRequests: counted(b.avg_duration_ms),
    totalWeightedOutputTps: total(b.output_tps),
    outputTpsRequests: counted(b.output_tps),
    totalWeightedInputTps: total(b.input_tps),
    inputTpsRequests: counted(b.input_tps),
    totalWeightedEffectiveTps: total(b.effective_tps),
    effectiveTpsRequests: counted(b.effective_tps),
  };
}

export function aggregateBuckets(
  buckets: MetricBucketResponse[],
): AggregatedBucket[] {
  const map = new Map<number, AggregatedBucket>();
  for (const b of buckets) {
    const ts = Math.floor(b.bucket_start / 1000);
    const ex = map.get(ts);
    if (ex) {
      accumulate(ex, b);
    } else {
      map.set(ts, newBucket(b));
    }
  }
  return Array.from(map.values()).sort((a, b) => a.ts - b.ts);
}

export type PerServiceSeries = {
  serviceName: string;
  buckets: AggregatedBucket[];
};

export function groupByService(
  buckets: MetricBucketResponse[],
): PerServiceSeries[] {
  const byService = new Map<string, AggregatedBucket[]>();
  for (const b of buckets) {
    const name = b.service ?? "unknown";
    const arr = byService.get(name) ?? [];
    const ts = Math.floor(b.bucket_start / 1000);
    const ex = arr.find((a) => a.ts === ts);
    if (ex) {
      accumulate(ex, b);
    } else {
      arr.push(newBucket(b));
    }
    byService.set(name, arr);
  }
  return Array.from(byService.entries())
    .map(([serviceName, buckets]) => ({
      serviceName,
      buckets: buckets.sort((a, b) => a.ts - b.ts),
    }))
    .sort(
      (a, b) =>
        b.buckets.reduce((s, x) => s + x.requestCount, 0) -
        a.buckets.reduce((s, x) => s + x.requestCount, 0),
    );
}

// One time grid for the errors card: epoch-aligned buckets (matching the
// backend's `(timestamp_ms / bucket) * bucket` grid) with error counts mapped
// from the aggregated metric buckets, and failed starts and restarts binned
// onto the same grid. Every series is zero-filled across the window so the
// lines sit on the axis between incidents. A crash is not a failed start and
// has no line here. It need not show as an error either: a response that was
// cut short while streaming is recorded with the 200 already sent.
export function toErrorsData(
  buckets: readonly AggregatedBucket[],
  failures: readonly ServiceFailureEntry[],
  restarts: readonly ServiceRestartEntry[],
  sinceMs: number,
  endMs: number,
  bucketWidthMs: number,
): (number | null)[][] {
  const firstBucketMs = Math.floor(sinceMs / bucketWidthMs) * bucketWidthMs;
  const binCount = Math.max(
    1,
    Math.ceil((endMs - firstBucketMs) / bucketWidthMs),
  );
  const ts: number[] = [];
  const errors: number[] = [];
  const failedStarts: number[] = [];
  const restartCounts: number[] = [];
  for (let i = 0; i < binCount; i++) {
    ts.push(Math.floor((firstBucketMs + i * bucketWidthMs) / 1000));
    errors.push(0);
    failedStarts.push(0);
    restartCounts.push(0);
  }
  const binOf = (ms: number) =>
    Math.floor((ms - firstBucketMs) / bucketWidthMs);
  for (const b of buckets) {
    const i = binOf(b.ts * 1000);
    if (i >= 0 && i < binCount) errors[i] = (errors[i] ?? 0) + b.errorCount;
  }
  for (const f of failures) {
    if (!isStartFailure(f.kind)) continue;
    const i = binOf(f.at_ms);
    if (i >= 0 && i < binCount) failedStarts[i] = (failedStarts[i] ?? 0) + 1;
  }
  for (const r of restarts) {
    const i = binOf(r.at_ms);
    if (i >= 0 && i < binCount) restartCounts[i] = (restartCounts[i] ?? 0) + 1;
  }
  return [ts, errors, failedStarts, restartCounts];
}
