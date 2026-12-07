// One service in the list: favourite star, name, state, footprint, tags,
// a request sparkline, and a start/stop button. A plain click on the row
// navigates to the service; the name is also a link, so keyboard focus
// and new-tab opening go through the anchor. The controls stop
// propagation so clicking them does not navigate.

import { useId, type Ref } from "react";
import { useTranslation } from "react-i18next";
import { Link, useNavigate } from "react-router-dom";

import type { ServiceSummary } from "../../../api/client.ts";
import { formatBytes } from "../../../util.ts";
import { Button } from "../../ui/button/Button.tsx";
import { cn } from "../../ui/cn.ts";
import { Sparkline } from "../../ui/data/Sparkline.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Icon } from "../../ui/icon/Icon.tsx";
import { rowVariants } from "../../ui/layout/rowVariants.ts";
import { Chip } from "../../ui/status/Chip.tsx";
import { stateTone } from "../../ui/status/stateTone.ts";
import { availableActions } from "../detail/serviceActions.ts";
import { useServiceAction } from "../detail/useServiceAction.ts";
import { RowFootprint } from "./RowFootprint.tsx";

export function ServiceListRow({
  service,
  href,
  selected,
  current,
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
  const verdictId = useId();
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
        <div className="flex size-control-sm shrink-0 items-center justify-center pointer-coarse:size-touch">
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
              className="pointer-coarse:size-touch"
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
          aria-describedby={verdict ? verdictId : undefined}
          data-service-link=""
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
            className="size-control-sm pointer-coarse:size-touch"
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
            "inline-flex size-control-sm shrink-0 items-center justify-center pointer-coarse:size-touch",
            favourite ? "text-warn" : "text-faint hover:text-soft",
          )}
        >
          <Icon name="star" size="3.5" filled={favourite} />
        </button>
        <RowFootprint service={service} />
        {service.has_mmproj && <Chip tone="vision">vision</Chip>}
        {service.modality === "embedding" && (
          <Chip tone="embedding">embedding</Chip>
        )}
        {inflight > 0 && (
          <Chip tone="accent">
            {t("services.list.inflight", { count: inflight })}
          </Chip>
        )}
        {disabled && service.disabled_reason && (
          <Chip
            tone={
              stateTone("disabled", service.disabled_reason) === "danger"
                ? "danger"
                : "neutral"
            }
          >
            {t(`services.disabledReasons.${service.disabled_reason}`)}
          </Chip>
        )}
        {verdict === "does_not_fit" && (
          <Chip tone="danger">{t("services.list.wontFit")}</Chip>
        )}
        {verdict === "needs_eviction" && (
          <Chip tone="warn">{t("serviceDetail.needsEviction")}</Chip>
        )}
        {verdict && (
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
