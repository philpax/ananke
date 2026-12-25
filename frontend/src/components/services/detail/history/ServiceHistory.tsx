// A service's activity over the shared time range: totals, then request,
// token, throughput, and error/restart charts.

import { useTranslation } from "react-i18next";

import { useFailures, useMetrics, useRestarts } from "../../../../api/hooks.ts";
import {
  aggregateBuckets,
  toErrorsData,
} from "../../../../api/metrics-aggregate.ts";
import { bucketMsOf } from "../../../../util.ts";
import { errorsSeries } from "../../../metrics/errorsSeries.ts";
import { Chart, type ChartSeries } from "../../../ui/chart/Chart.tsx";
import { Stat } from "../../../ui/data/Stat.tsx";
import { TimeRangeSelect } from "../../../ui/form/TimeRangeSelect.tsx";
import { rangeLabel, type TimeRange } from "../../../ui/form/timeRange.ts";
import { endWith, type ResolvedRange } from "../../../ui/form/useTimeRange.ts";
import { Panel } from "../../../ui/layout/Panel.tsx";
import { summariseBuckets } from "./historySummary.ts";

export function ServiceHistory({
  name,
  range,
  resolved,
  onRangeChange,
}: {
  readonly name: string;
  readonly range: TimeRange;
  readonly resolved: ResolvedRange;
  readonly onRangeChange: (range: TimeRange) => void;
}) {
  const { t } = useTranslation();
  const { since, until, bucket } = resolved;
  const metrics = useMetrics({ service: name, since, until, bucket });
  const failures = useFailures(name, since, until);
  const restarts = useRestarts(name, since, until);
  const end = endWith(resolved, [
    ...(failures.data ?? []),
    ...(restarts.data ?? []),
  ]);
  const buckets = aggregateBuckets(metrics.data?.buckets ?? []);
  const summary = summariseBuckets(buckets);
  const xMin = since / 1000;
  const xMax = end / 1000;
  const fixed = (v: number | null, digits: number, unit = "") =>
    v === null ? "—" : `${v.toFixed(digits)}${unit}`;
  const ts = buckets.map((b) => b.ts);
  const rate = (sum: number, n: number) => (n > 0 ? sum / n : null);

  const tpsSeries: ChartSeries[] = [
    ...(summary.hasSplitTps
      ? ([
          {
            label: t("stats.tpsIn"),
            color: "series-1",
            fill: true,
            unit: "tok/s",
          },
          {
            label: t("stats.tpsOut"),
            color: "series-2",
            fill: true,
            unit: "tok/s",
          },
        ] satisfies ChartSeries[])
      : []),
    {
      label: t("stats.tpsEffective"),
      color: "series-3",
      fill: true,
      unit: "tok/s",
    },
  ];

  return (
    <>
      <Panel
        heading={t("services.detail.activity")}
        actions={<TimeRangeSelect value={range} onChange={onRangeChange} />}
        padding="none"
      >
        <div className="grid grid-cols-2 gap-px bg-line sm:grid-cols-4">
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.requestsInPeriod", {
              range: rangeLabel(range, t),
            })}
            value={summary.requests}
          />
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.errors")}
            value={summary.errors}
          />
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.inputTokens")}
            value={summary.inputTokens.toLocaleString()}
          />
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.outputTokens")}
            value={summary.outputTokens.toLocaleString()}
          />
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.avgLatency")}
            value={fixed(summary.avgLatencyMs, 0, "ms")}
          />
          {summary.hasSplitTps && (
            <>
              <Stat
                className="bg-panel p-3"
                label={t("serviceDetail.avgTpsIn")}
                value={fixed(summary.avgInputTps, 1)}
              />
              <Stat
                className="bg-panel p-3"
                label={t("serviceDetail.avgTpsOut")}
                value={fixed(summary.avgOutputTps, 1)}
              />
            </>
          )}
          <Stat
            className="bg-panel p-3"
            label={t("serviceDetail.avgTpsEffective")}
            value={fixed(summary.avgEffectiveTps, 1)}
          />
        </div>
      </Panel>
      <div className="grid grid-cols-1 gap-4 @min-detail-2col/detail:grid-cols-2">
        <Panel heading={t("stats.requestRate")}>
          <Chart
            xMin={xMin}
            xMax={xMax}
            data={[ts, buckets.map((b) => b.requestCount)]}
            series={[
              { label: t("stats.requests"), color: "series-1", fill: true },
            ]}
          />
        </Panel>
        <Panel heading={t("stats.tokenThroughput")}>
          <Chart
            xMin={xMin}
            xMax={xMax}
            data={[
              ts,
              buckets.map((b) => b.promptTokens),
              buckets.map((b) => b.completionTokens),
            ]}
            series={[
              { label: t("stats.tokensIn"), color: "series-1", fill: true },
              { label: t("stats.tokensOut"), color: "series-2", fill: true },
            ]}
          />
        </Panel>
        <Panel heading={t("stats.tokensPerSecond")}>
          <Chart
            xMin={xMin}
            xMax={xMax}
            data={[
              ts,
              ...(summary.hasSplitTps
                ? [
                    buckets.map((b) =>
                      rate(b.totalWeightedInputTps, b.inputTpsRequests),
                    ),
                    buckets.map((b) =>
                      rate(b.totalWeightedOutputTps, b.outputTpsRequests),
                    ),
                  ]
                : []),
              buckets.map((b) =>
                rate(b.totalWeightedEffectiveTps, b.effectiveTpsRequests),
              ),
            ]}
            series={tpsSeries}
          />
        </Panel>
        {/* The failed start, the error storm after it, and the watchdog
            firing a storm provokes belong on the same axis. */}
        <Panel heading={t("stats.errorsChart")}>
          <Chart
            xMin={xMin}
            xMax={xMax}
            data={toErrorsData(
              buckets,
              failures.data ?? [],
              restarts.data ?? [],
              since,
              end,
              bucketMsOf(bucket),
            )}
            series={errorsSeries(t)}
          />
        </Panel>
      </div>
    </>
  );
}
