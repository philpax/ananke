// One service in the list: favourite star, name, state, footprint,
// right-aligned indicator icons, a request sparkline, and a start/stop
// button. A plain click on the row
// navigates to the service; the name is also a link, so keyboard focus
// and new-tab opening go through the anchor. The controls stop
// propagation so clicking them does not navigate.

import { useId, type Ref } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import type { DisableReason, ServiceSummary } from "../../../api/client.ts";
import { formatBytes } from "../../../util.ts";
import { Button } from "../../ui/button/Button.tsx";
import { cn } from "../../ui/cn.ts";
import { Sparkline } from "../../ui/data/Sparkline.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Icon } from "../../ui/icon/Icon.tsx";
import { rowVariants } from "../../ui/layout/rowVariants.ts";
import { StatusDot } from "../../ui/status/StatusDot.tsx";
import {
  isFaultReason,
  reasonLabelKey,
  stateLabelKey,
  stateTone,
} from "../../ui/status/stateTone.ts";
import { availableActions } from "../detail/serviceActions.ts";
import { useServiceAction } from "../detail/useServiceAction.ts";
import { UnlistedMark } from "../UnlistedMark.tsx";
import { RowFootprint } from "./RowFootprint.tsx";
import { serviceItem } from "./listGrouping.ts";

export function ServiceListRow({
  service,
  href,
  selected,
  current,
  showState,
  favourite,
  onFavourite,
  spark,
  xMin,
  xMax,
  linkRef,
}: {
  readonly service: ServiceSummary;
  readonly href: string;
  readonly selected: boolean;
  /// The row holding the list's single tab stop.
  readonly current: boolean;
  /// Whether to name the state, for a list whose headings do not.
  readonly showState: boolean;
  readonly favourite: boolean;
  readonly onFavourite: () => void;
  readonly spark: { ts: number[]; counts: number[] } | undefined;
  readonly xMin: number;
  readonly xMax: number;
  readonly linkRef?: Ref<HTMLAnchorElement>;
}) {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const action = useServiceAction(service.name);
  const toggle = availableActions(service.state).toggle;
  const tabIndex = current ? 0 : -1;
  const disabled = service.state === "disabled";
  const verdict = disabled ? undefined : service.fit_verdict?.kind;
  const stateId = useId();
  const verdictId = useId();
  const describesVerdict =
    verdict === "does_not_fit" || verdict === "needs_eviction";
  const describedBy = [showState && stateId, describesVerdict && verdictId]
    .filter(Boolean)
    .join(" ");
  const shortfalls =
    service.fit_verdict?.kind === "does_not_fit"
      ? service.fit_verdict.shortfalls
          .map((s) =>
            t("serviceDetail.shortfall", {
              device: s.device,
              requested: formatBytes(s.requested_bytes),
              available: formatBytes(s.available_bytes),
            }),
          )
          .join("; ")
      : "";
  const inflight = service.inflight_count ?? 0;

  return (
    <li
      onClick={(e) => {
        if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey)
          return;
        if ((e.target as Element).closest("a")) return;
        // Focus the link as clicking it would, so the list's tab stop moves
        // to this row.
        e.currentTarget.querySelector("a")?.focus({ preventScroll: true });
        navigate(href);
      }}
      className={cn(
        "group relative flex flex-col border-b border-line px-2 py-1.5",
        rowVariants({
          selected,
          severity:
            stateTone(service.state, service.disabled_reason) === "danger"
              ? "danger"
              : "neutral",
        }),
      )}
    >
      <div className="flex min-w-0 items-center gap-1.5">
        <div className="flex size-control-sm shrink-0 items-center justify-center">
          {toggle && (
            <Button
              size="icon-sm"
              tone="quiet"
              tabIndex={tabIndex}
              aria-label={t(`services.actions.${toggle}`)}
              title={t(`services.actions.${toggle}`)}
              disabled={action.pending}
              onClick={(e) => {
                e.stopPropagation();
                action.run(toggle);
              }}
            >
              <Icon name={toggle} size="3.5" />
            </Button>
          )}
        </div>
        <Link
          ref={linkRef}
          to={href}
          tabIndex={tabIndex}
          aria-current={selected ? "page" : undefined}
          aria-describedby={describedBy || undefined}
          data-list-item={serviceItem(service.name)}
          className={cn(
            "min-w-0 flex-1 font-mono text-sm wrap-anywhere",
            verdict === "does_not_fit" ? "text-danger" : "text-ink",
          )}
        >
          {service.name}
        </Link>
      </div>
      {service.state === "running" && (
        <div className="flex min-w-0 items-center gap-x-2">
          <CopyButton
            value={service.name}
            tabIndex={tabIndex}
            className="size-control-sm"
          />
          <div className="h-5 min-w-0 flex-1 @max-list-spark/list:hidden">
            <Sparkline
              data={spark ? [spark.ts, spark.counts] : [[], []]}
              color="series-1"
              height={20}
              xMin={xMin}
              xMax={xMax}
            />
          </div>
        </div>
      )}
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
        <button
          type="button"
          aria-pressed={favourite}
          aria-label={t("services.list.favourite", { name: service.name })}
          tabIndex={tabIndex}
          onClick={(e) => {
            e.stopPropagation();
            onFavourite();
          }}
          className={cn(
            "inline-flex size-control-sm shrink-0 items-center justify-center",
            favourite ? "text-warn" : "text-faint hover:text-soft",
          )}
        >
          <Icon name="star" size="3.5" filled={favourite} />
        </button>
        {showState && (
          <span
            id={stateId}
            className="inline-flex shrink-0 items-center gap-1.5 text-xs text-body"
          >
            {/* A tone, because a dot given the state carries it as a title,
                and a screen reader would read it out twice. */}
            <StatusDot
              tone={stateTone(service.state, service.disabled_reason)}
            />
            {t(stateLabelKey(service.state))}
          </span>
        )}
        <RowFootprint service={service} />
        <span className="ml-auto flex shrink-0 items-center gap-2 font-mono text-xs text-soft">
          {service.has_mmproj && (
            <span className="inline-flex items-center" title="vision">
              <Icon name="eye" size="3.5" className="text-vision" />
              <span className="sr-only">vision</span>
            </span>
          )}
          {service.modality === "embedding" && (
            <span className="inline-flex items-center" title="embedding">
              <Icon name="scatter" size="3.5" className="text-embedding" />
              <span className="sr-only">embedding</span>
            </span>
          )}
          <UnlistedMark service={service} />
          {inflight > 0 && (
            <span
              className="inline-flex items-center gap-1"
              title={t("services.list.inflight", { count: inflight })}
            >
              <Icon name="events" size="3.5" className="text-accent" />
              <span aria-hidden="true" className="tabular-nums">
                {inflight}
              </span>
              <span className="sr-only">
                {t("services.list.inflight", { count: inflight })}
              </span>
            </span>
          )}
          {disabled && service.disabled_reason && (
            <DisabledReason reason={service.disabled_reason} />
          )}
        </span>
        {describesVerdict && (
          <span id={verdictId} className="sr-only">
            {verdict === "does_not_fit"
              ? `${t("serviceDetail.noPlacementFits")} ${shortfalls}`
              : t("serviceDetail.needsEviction")}
          </span>
        )}
      </div>
      {action.error && (
        <p role="alert" className="pl-8 text-xs wrap-anywhere text-danger">
          {action.error}
        </p>
      )}
    </li>
  );
}

/// Why a service is disabled. A fault has its own icon and spells the reason
/// out, so it differs from an operator's choice by more than its colour.
function DisabledReason({ reason }: { readonly reason: DisableReason }) {
  const { t } = useTranslation();
  const label = t(reasonLabelKey(reason));
  if (isFaultReason(reason)) {
    return (
      <span className="inline-flex items-center gap-1 text-danger">
        <Icon name="alert" size="3.5" />
        {label}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center" title={label}>
      <Icon name="disable" size="3.5" className="text-soft" />
      <span className="sr-only">{label}</span>
    </span>
  );
}
