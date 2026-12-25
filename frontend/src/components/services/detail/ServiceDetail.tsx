// One service's detail pane: the header, what is wrong if something is, its
// configuration and placement panels, and its activity over the shared time
// range (history, recent events, and logs). Failures that the service has
// recovered from are history, and sit with it rather than leading the pane.
// The pane is its own scroller and container, so the panels go two-up by the
// pane's width rather than the window's.

import { useId } from "react";
import { useTranslation } from "react-i18next";

import type { ServiceSummary } from "../../../api/client.ts";
import { useServiceDetail } from "../../../api/hooks.ts";
import { LogsViewer } from "../../logs/LogsViewer.tsx";
import { Message } from "../../ui/feedback/Message.tsx";
import { useResolvedRange, useTimeRange } from "../../ui/form/useTimeRange.ts";
import { Panel } from "../../ui/layout/Panel.tsx";
import { AliasesPanel } from "./AliasesPanel.tsx";
import { ConfigurationPanel } from "./ConfigurationPanel.tsx";
import { ContextLimitsPanel } from "./ContextLimitsPanel.tsx";
import { DetailHeader, type HeaderService } from "./DetailHeader.tsx";
import { EstimatePanel } from "./EstimatePanel.tsx";
import { LaunchCommandPanel } from "./LaunchCommandPanel.tsx";
import { ModelPanel } from "./ModelPanel.tsx";
import { PlacementPanel } from "./PlacementPanel.tsx";
import { RuntimeStatePanel } from "./RuntimeStatePanel.tsx";
import { ServingPanel } from "./ServingPanel.tsx";
import { LastError } from "./history/LastError.tsx";
import { RecentProblems } from "./history/RecentProblems.tsx";
import { ServiceEvents } from "./history/ServiceEvents.tsx";
import { ServiceHistory } from "./history/ServiceHistory.tsx";
import { hasProblem } from "./history/problems.ts";

export function ServiceDetail({
  name,
  summary,
}: {
  readonly name: string;
  readonly summary: ServiceSummary | undefined;
}) {
  const { t } = useTranslation();
  const titleId = useId();
  const detail = useServiceDetail(name);
  const [range, setRange] = useTimeRange();
  const resolved = useResolvedRange(range);
  const d = detail.data;
  const failing = d !== undefined && hasProblem(d);
  const header: HeaderService | undefined = d
    ? { ...d, has_mmproj: d.model_info?.has_mmproj }
    : summary;

  return (
    // `relative` keeps the panels' visually hidden text, which is positioned
    // absolutely, inside this scroller. Without it, text below the fold makes
    // the page itself scroll into blank space.
    <section
      aria-labelledby={titleId}
      className="@container/detail relative h-full min-h-0 overflow-y-auto bg-canvas"
    >
      {header ? (
        <DetailHeader service={header} titleId={titleId} />
      ) : (
        <h1 id={titleId} className="sr-only">
          {name}
        </h1>
      )}
      <div className="flex flex-col gap-4 p-4">
        {detail.isPending && <Message kind="loading" />}
        {detail.error && (
          <Message
            kind="error"
            text={
              summary === undefined
                ? t("serviceDetail.notFound")
                : detail.error.message
            }
          />
        )}
        {/* Always there, because a live region only announces what changes
            in it, and laid out as if it were not. */}
        <div aria-live="polite" className="contents">
          {failing && <LastError detail={d} />}
        </div>
        {failing && <RecentProblems detail={d} />}
        {d && (
          <div className="grid grid-cols-1 gap-4 @min-detail-2col/detail:grid-cols-2">
            <PlacementPanel detail={d} />
            <ConfigurationPanel detail={d} />
            <RuntimeStatePanel detail={d} />
            {d.model_info && <ModelPanel model={d.model_info} />}
            <ContextLimitsPanel detail={d} />
            <AliasesPanel detail={d} />
            {d.serving && (
              <ServingPanel serving={d.serving} runtime={d.runtime} />
            )}
            {d.estimate && <EstimatePanel estimate={d.estimate} detail={d} />}
            <div className="@min-detail-2col/detail:col-span-2">
              <LaunchCommandPanel name={name} />
            </div>
          </div>
        )}
        {d?.modality !== "embedding" && (
          <ServiceHistory
            name={name}
            range={range}
            resolved={resolved}
            onRangeChange={setRange}
          />
        )}
        {d && !failing && <RecentProblems detail={d} />}
        <ServiceEvents name={name} resolved={resolved} />
        <Panel heading={t("serviceDetail.logs")} padding="none">
          <LogsViewer name={name} range={range} />
        </Panel>
      </div>
    </section>
  );
}
