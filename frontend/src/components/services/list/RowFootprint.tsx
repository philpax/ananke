// Where a service's memory would land: the total, and per device in that
// device's series colour. A service that cannot be placed reports what it
// needs rather than what it holds, and says so.

import { useTranslation } from "react-i18next";

import type { ServiceSummary } from "../../../api/client.ts";
import { formatBytes } from "../../../util.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";

export function RowFootprint({
  service,
}: {
  readonly service: ServiceSummary;
}) {
  const { t } = useTranslation();
  if (service.footprint_bytes == null) return null;
  const needed = service.fit_verdict?.kind === "does_not_fit";
  const devices = service.footprint_devices ?? [];
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-2 font-mono text-xs text-soft">
      <span className="shrink-0">
        {formatBytes(service.footprint_bytes)}
        {needed && ` ${t("services.footprintNeeded")}`}
      </span>
      {devices.length > 0 && (
        <span className="flex min-w-0 flex-wrap items-center gap-x-2 @max-list-spark/list:hidden">
          {devices.map((d) => (
            <span
              key={d.device}
              className="inline-flex shrink-0 items-center gap-1.5"
            >
              <DeviceLabel id={d.device} />
              {formatBytes(d.bytes)}
            </span>
          ))}
        </span>
      )}
    </span>
  );
}
