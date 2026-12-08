// Where a service's memory would land, one entry per device. Narrow lists
// hide it along with the sparkline. Devices a placement came up short on —
// needing eviction to fit, or not fitting at all — carry the danger colour
// on their byte figure while the device glyph keeps its accent, so the row
// shows which memory won't fit without a badge.

import type { ServiceSummary } from "../../../api/client.ts";
import { useDeviceName } from "../../../api/hooks.ts";
import { formatBytes } from "../../../util.ts";
import { cn } from "../../ui/cn.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";
import { shortfallDevices } from "./serviceList.ts";

export function RowFootprint({
  service,
}: {
  readonly service: ServiceSummary;
}) {
  const deviceName = useDeviceName();
  const devices = service.footprint_devices ?? [];
  const short = shortfallDevices(service);
  if (devices.length === 0) return null;
  return (
    <span className="flex min-w-0 flex-wrap items-center gap-x-2 font-mono text-xs text-soft @max-list-spark/list:hidden">
      {devices.map((d) => (
        <span
          key={d.device}
          className={cn(
            "inline-flex shrink-0 items-center gap-1.5",
            short.has(d.device) && "text-danger",
          )}
        >
          <DeviceLabel device={{ id: d.device, name: deviceName(d.device) }} />
          {formatBytes(d.bytes)}
        </span>
      ))}
    </span>
  );
}
