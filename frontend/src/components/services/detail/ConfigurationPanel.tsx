// How the service is set up: its template, lifecycle, API exposure, and a
// command service's settings that its launch command does not show. The
// state that varies between runs lives in RuntimeStatePanel.

import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import type { ServiceDetail } from "../../../api/client.ts";
import { formatDuration } from "../../../util.ts";
import { FactList } from "../../ui/data/FactList.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Panel } from "../../ui/layout/Panel.tsx";

export function ConfigurationPanel({
  detail,
}: {
  readonly detail: ServiceDetail;
}) {
  const { t } = useTranslation();
  const { command } = detail;
  const shutdown = command?.shutdown_command?.join(" ");
  return (
    <Panel heading={t("serviceDetail.configuration")}>
      <FactList
        facts={[
          {
            label: t("serviceDetail.template"),
            value: detail.template,
            mono: true,
          },
          detail.group && {
            label: t("serviceDetail.group"),
            value: detail.group.replaceAll("/", " / "),
          },
          {
            label: t("serviceDetail.lifecycle"),
            value: t(`serviceDetail.lifecycles.${detail.lifecycle}`),
          },
          {
            label: t("serviceDetail.priority"),
            value: detail.priority,
            mono: true,
          },
          {
            label: t("serviceDetail.openaiApi"),
            value: t(`serviceDetail.openaiListing.${openaiListing(detail)}`),
          },
          {
            label: t("serviceDetail.publicPort"),
            value: detail.port,
            mono: true,
          },
          command?.upstream_model && {
            label: t("serviceDetail.upstreamModel"),
            value: command.upstream_model,
            mono: true,
          },
          command?.workdir && {
            label: t("serviceDetail.workdir"),
            value: command.workdir,
            mono: true,
          },
          shutdown && {
            label: t("serviceDetail.shutdownCommand"),
            value: (
              <span className="inline-flex items-start gap-1">
                <span className="font-mono text-xs break-all">{shutdown}</span>
                <CopyButton
                  value={shutdown}
                  label={t("serviceDetail.shutdownCommand")}
                />
              </span>
            ),
          },
          {
            label: t("serviceDetail.idleTimeout"),
            value: idleTimeout(detail, t),
            mono: true,
          },
        ]}
      />
    </Panel>
  );
}

function idleTimeout(detail: ServiceDetail, t: TFunction): string {
  if (detail.lifecycle === "persistent")
    return t("serviceDetail.neverPersistent");
  if (detail.idle_timeout_ms == null) return t("serviceDetail.neverIdle");
  return formatDuration(detail.idle_timeout_ms);
}

function openaiListing(
  detail: ServiceDetail,
): "listed" | "unlisted" | "unavailable" {
  if (!detail.openai_compat) return "unavailable";
  return detail.listed ? "listed" : "unlisted";
}
