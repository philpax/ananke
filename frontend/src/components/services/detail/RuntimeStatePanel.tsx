// What the running service looks like right now: its process, last
// activity, run sequence, private port, and container identity — the state
// that varies between runs rather than how the service is configured. For a
// persistent service that is not loaded, also what it waits for.

import type { TFunction } from "i18next";
import { useTranslation } from "react-i18next";

import type { ReturnWait, ServiceDetail } from "../../../api/client.ts";
import { formatTimestamp, relativeTime } from "../../../util.ts";
import { FactList } from "../../ui/data/FactList.tsx";
import { CopyButton } from "../../ui/feedback/CopyButton.tsx";
import { Panel } from "../../ui/layout/Panel.tsx";

export function RuntimeStatePanel({
  detail,
}: {
  readonly detail: ServiceDetail;
}) {
  const { t } = useTranslation();
  const { container, command } = detail;
  return (
    <Panel heading={t("serviceDetail.runtimeState")}>
      <FactList
        facts={[
          detail.return_wait && {
            label: t("serviceDetail.returns"),
            value: returnCondition(detail.return_wait, t),
          },
          {
            label: t("serviceDetail.pid"),
            value: detail.pid ?? "—",
            mono: true,
          },
          {
            label: t("serviceDetail.lastUsed"),
            value:
              detail.last_used_ms != null
                ? relativeTime(detail.last_used_ms)
                : "—",
            title:
              detail.last_used_ms != null
                ? formatTimestamp(detail.last_used_ms)
                : undefined,
            mono: true,
          },
          {
            label: t("serviceDetail.runId"),
            value: detail.run_id ?? "—",
            mono: true,
          },
          {
            label: t("serviceDetail.privatePort"),
            value:
              command == null
                ? `:${detail.private_port}`
                : t(
                    command.private_port_fixed
                      ? "serviceDetail.portFixed"
                      : "serviceDetail.portFromPool",
                    { port: detail.private_port },
                  ),
            mono: true,
          },
          container && {
            label: t("serviceDetail.containerRuntime"),
            value: `${container.runtime} · ${container.image}`,
            mono: true,
          },
          container && {
            label: t("serviceDetail.containerNetwork"),
            value: container.network,
            mono: true,
          },
          container?.container_id && {
            label: t("serviceDetail.containerId"),
            value: (
              <span className="inline-flex items-center gap-1">
                <span className="font-mono text-xs">
                  {container.container_id.slice(0, 12)}
                </span>
                <CopyButton value={container.container_id} />
              </span>
            ),
          },
          container?.container_name && {
            label: t("serviceDetail.containerName"),
            value: container.container_name,
            mono: true,
          },
        ]}
      />
    </Panel>
  );
}

function returnCondition(wait: ReturnWait, t: TFunction): string {
  switch (wait.kind) {
    case "on_demand_loaded":
      return t("serviceDetail.returnsAfterOnDemand");
    case "delay":
      return t("serviceDetail.returnsNotBefore", {
        time: formatTimestamp(wait.until_ms),
      });
    default: {
      const unreachable: never = wait;
      return unreachable;
    }
  }
}
