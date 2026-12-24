// Dated rows about one service: when, what kind, and one line about it. Each
// row stacks its fields, unless the panel is an `activity` container that is
// wide enough for a table under a column header. The rows share one grid, so
// that the header lines up with whatever width the kinds need.

import { useTranslation } from "react-i18next";

import { formatTimestamp, relativeTime } from "../../../../util.ts";
import { useSteppedNow } from "../../../ui/form/useTimeRange.ts";
import { ColumnHeader } from "../../../ui/layout/ColumnHeader.tsx";

export type HistoryRow = {
  readonly atMs: number;
  readonly type: string;
  readonly summary: string;
};

export function HistoryRows({
  rows,
}: {
  readonly rows: readonly HistoryRow[];
}) {
  const { t } = useTranslation();
  const now = useSteppedNow(1_000);
  return (
    <div className="flex min-h-0 flex-1 flex-col @min-activity-cols/activity:grid @min-activity-cols/activity:grid-cols-[5.5rem_auto_minmax(0,1fr)] @min-activity-cols/activity:grid-rows-[auto_minmax(0,1fr)]">
      <ColumnHeader className="col-span-full hidden grid-cols-subgrid bg-panel-head @min-activity-cols/activity:grid">
        <span>{t("events.time")}</span>
        <span>{t("events.type")}</span>
        <span>{t("events.summary")}</span>
      </ColumnHeader>
      <ol className="min-h-0 flex-1 divide-y divide-line overflow-auto @min-activity-cols/activity:col-span-full @min-activity-cols/activity:grid @min-activity-cols/activity:auto-rows-max @min-activity-cols/activity:grid-cols-subgrid">
        {rows.map((row, i) => (
          <li
            key={`${row.atMs}-${row.type}-${i}`}
            className="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-4 py-2 text-sm @min-activity-cols/activity:col-span-full @min-activity-cols/activity:grid @min-activity-cols/activity:grid-cols-subgrid @min-activity-cols/activity:items-center @min-activity-cols/activity:gap-y-0"
          >
            <time
              dateTime={new Date(row.atMs).toISOString()}
              title={formatTimestamp(row.atMs)}
              className="shrink-0 font-mono text-xs text-muted tabular-nums"
            >
              {relativeTime(row.atMs, now)}
            </time>
            <span className="shrink-0 text-xs text-muted">{row.type}</span>
            <span className="min-w-0 basis-full wrap-anywhere text-body @min-activity-cols/activity:basis-auto">
              {row.summary}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}
