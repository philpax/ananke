// A service's stored failures beside its auto-restarts, whatever the shared
// time range: the newest few, which outlast a restart of the daemon. A list
// with nothing in it is left out. The reasons are long and the panels often
// narrow, so the rows always stack.

import { useTranslation } from "react-i18next";

import type { ServiceDetail } from "../../../../api/client.ts";
import { cn } from "../../../ui/cn.ts";
import { Panel } from "../../../ui/layout/Panel.tsx";
import { failureLabelKey } from "../../../ui/status/stateTone.ts";
import { HistoryRows, type HistoryRow } from "./HistoryRows.tsx";
import { earlierFailures } from "./problems.ts";

export function RecentProblems({ detail }: { readonly detail: ServiceDetail }) {
  const { t } = useTranslation();
  const lists = [
    {
      heading: t(
        detail.last_error == null
          ? "serviceDetail.recentFailures"
          : "serviceDetail.earlierFailures",
      ),
      rows: earlierFailures(detail).map((f) => ({
        atMs: f.at_ms,
        type: t(failureLabelKey(f.kind)),
        summary: f.message,
      })),
    },
    {
      heading: t("serviceDetail.recentRestarts"),
      rows: (detail.recent_restarts ?? []).map((r) => ({
        atMs: r.at_ms,
        type: r.trigger,
        summary: r.detail,
      })),
    },
  ].filter((list) => list.rows.length > 0) satisfies readonly {
    readonly heading: string;
    readonly rows: readonly HistoryRow[];
  }[];
  if (lists.length === 0) return null;
  return (
    <div
      className={cn(
        "grid grid-cols-1 items-start gap-4",
        lists.length > 1 && "@min-detail-2col/detail:grid-cols-2",
      )}
    >
      {lists.map(({ heading, rows }) => (
        <Panel
          key={heading}
          heading={heading}
          padding="none"
          className="max-h-64"
        >
          <HistoryRows rows={rows} />
        </Panel>
      ))}
    </div>
  );
}
