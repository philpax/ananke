// One device's memory in the band: the device's identity as a glyph with
// the GPU index as a subscript, its name, the usage percent, the memory
// bar, and the used/total GiB. The holder list shown on hover or focus
// lives in DeviceCells' overlay, outside the row's scroll container.

import { useTranslation } from "react-i18next";

import type { DeviceSummary } from "../../../api/client.ts";
import { formatBytes, shortDeviceName } from "../../../util.ts";
import { cn } from "../../ui/cn.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";
import { MemoryBar } from "../../ui/data/MemoryBar.tsx";
import { toneText } from "../../ui/tone.ts";
import { deviceUsage, usageTone } from "./hardware.ts";

type DeviceCellProps = {
  readonly device: DeviceSummary;
  readonly kind: "gpu" | "cpu";
  /// The overlay tooltip's id, so the cell can describe itself with it.
  readonly describedBy: string;
};

export function DeviceCell({ device, kind, describedBy }: DeviceCellProps) {
  const { t } = useTranslation();
  const usage = deviceUsage(device);
  const percent = Math.round(usage.percent);
  const tone = toneText({ tone: usageTone(usage.percent) });
  const name =
    kind === "gpu" ? shortDeviceName(device.name) : t("band.hostMemory");

  return (
    <div
      tabIndex={0}
      role="group"
      aria-label={`${device.id} ${name}`}
      aria-describedby={describedBy}
      className="min-w-0 bg-device -outline-offset-2"
    >
      <div className="relative flex h-full min-w-0 flex-col justify-center gap-1.5 overflow-hidden p-3.5">
        <div
          aria-hidden="true"
          className="flex min-w-0 items-center gap-2 text-xs"
        >
          <DeviceLabel
            device={{ id: device.id, name }}
            className="shrink-0 font-mono font-bold"
          />
          <span className="truncate text-soft">{name}</span>
          <span className={cn("ml-auto font-semibold tabular-nums", tone)}>
            {percent}%
          </span>
        </div>
        <MemoryBar
          variant="device"
          total={usage.total}
          used={usage.used}
          pledged={usage.pledgedBeyondUsed}
          label={t("band.usage", {
            percent,
            used: formatBytes(usage.used),
            total: formatBytes(usage.total),
            pledged: formatBytes(usage.pledgedBeyondUsed),
          })}
          className="shrink-0"
        />
        <span
          aria-hidden="true"
          className="truncate text-xs text-soft tabular-nums"
        >
          {t("band.gib", {
            used: (usage.used / GIB).toFixed(1),
            total: (usage.total / GIB).toFixed(0),
          })}
        </span>
      </div>
    </div>
  );
}

const GIB = 1024 ** 3;
