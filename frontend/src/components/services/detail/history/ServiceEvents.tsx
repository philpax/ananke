// The newest events about one service within the shared range: state
// changes (with why it was disabled), failed starts, drift corrections,
// auto-restarts, and reloads that touched it.

import { useTranslation } from "react-i18next";
import { Link, useLocation } from "react-router-dom";

import {
  useEventFeed,
  useFailures,
  useRestarts,
} from "../../../../api/hooks.ts";
import { eventTypeLabelKey } from "../../../events/eventLog.ts";
import { summarizeEvent } from "../../../events/eventSummary.ts";
import { EmptyState } from "../../../ui/feedback/EmptyState.tsx";
import { rangeSearch } from "../../../ui/form/timeRange.ts";
import type { ResolvedRange } from "../../../ui/form/useTimeRange.ts";
import { Panel } from "../../../ui/layout/Panel.tsx";
import { HistoryRows } from "./HistoryRows.tsx";
import { serviceEvents } from "./serviceEvents.ts";

const SHOWN = 20;

export function ServiceEvents({
  name,
  resolved,
}: {
  readonly name: string;
  readonly resolved: ResolvedRange;
}) {
  const { t } = useTranslation();
  const { search } = useLocation();
  const feed = useEventFeed();
  const { since, until, end } = resolved;
  const restarts = useRestarts(name, since, until ?? end);
  const failures = useFailures(name, since, until ?? end);
  // A rolling range's end lags the clock by up to a step; events newer
  // than it still belong.
  const upper = until ?? Number.MAX_SAFE_INTEGER;
  const events = serviceEvents(
    feed.data?.events ?? [],
    { restarts: restarts.data ?? [], failures: failures.data ?? [] },
    name,
    since,
    upper,
  ).slice(0, SHOWN);

  return (
    <Panel
      heading={t("services.detail.recentEvents")}
      actions={
        <Link
          to={`/events${rangeSearch(search)}`}
          className="text-xs text-accent-text hover:underline"
        >
          {t("services.detail.allEvents")}
        </Link>
      }
      padding="none"
      className="@container/activity flex h-64 flex-col"
    >
      {events.length === 0 ? (
        <EmptyState message={t("services.detail.noEvents")} />
      ) : (
        <HistoryRows
          rows={events.map((event) => ({
            atMs: event.at_ms,
            type: t(eventTypeLabelKey(event.type)),
            summary: summarizeEvent(event, t),
          }))}
        />
      )}
    </Panel>
  );
}
