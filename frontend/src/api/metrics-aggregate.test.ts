import { describe, expect, it } from "vitest";

import type { MetricBucketResponse } from "./client.ts";
import { aggregateBuckets, groupByService } from "./metrics-aggregate.ts";

function bucket(extra: Partial<MetricBucketResponse>): MetricBucketResponse {
  return {
    service: "demo",
    bucket_start: 0,
    request_count: 1,
    prompt_tokens: 0,
    completion_tokens: 0,
    error_count: 0,
    rejected_count: 0,
    ...extra,
  };
}

/// One service was turned away nine times and answered once, slowly; the
/// other answered once, fast.
const rejecting = bucket({
  request_count: 10,
  error_count: 9,
  rejected_count: 9,
  avg_duration_ms: 3000,
  output_tps: 10,
});
const healthy = bucket({
  service: "other",
  avg_duration_ms: 1000,
  output_tps: 30,
});

describe("rejected requests", () => {
  it("count as requests and errors", () => {
    const [all] = aggregateBuckets([rejecting, healthy]);
    expect(all?.requestCount).toBe(11);
    expect(all?.errorCount).toBe(9);
  });

  it("do not weigh on latency or token rates", () => {
    for (const buckets of [
      [rejecting, healthy],
      [healthy, rejecting],
    ]) {
      const [all] = aggregateBuckets(buckets);
      expect(all?.timedRequests).toBe(2);
      expect(all?.totalDurationMs).toBe(4000);
      expect(all?.outputTpsRequests).toBe(2);
      expect(all?.totalWeightedOutputTps).toBe(40);
    }
  });

  it("leave a bucket without a single answer without an average", () => {
    const [series] = groupByService([
      bucket({ request_count: 4, error_count: 4, rejected_count: 4 }),
    ]);
    expect(series?.buckets[0]?.timedRequests).toBe(0);
    expect(series?.buckets[0]?.requestCount).toBe(4);
  });
});
