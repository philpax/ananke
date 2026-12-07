// Where a service's memory would land, one entry per device. Narrow lists
// hide it along with the sparkline.

import type { ServiceSummary } from "../../../api/client.ts";
import { formatBytes } from "../../../util.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";

export function RowFootprint({
  service,
}: {
  readonly service: ServiceSummary;
}) {
  const devices = service.footprint_devices ?? [];
  if (devices.length === 0) return null;
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-2 font-mono text-xs text-soft @max-list-spark/list:hidden">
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
  );
}
