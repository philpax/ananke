// One device's memory in the band: the device's identity as a glyph with
// the GPU index as a subscript, its name, the usage percent, the memory
// bar, and the used/total GiB.
//
// Hovering or focusing the cell shows which services hold memory on the
// device; narrow screens suppress the list instead of showing it in place.

import { useId } from "react";
import { useTranslation } from "react-i18next";

import type { DeviceSummary } from "../../../api/client.ts";
import { formatBytes, shortDeviceName } from "../../../util.ts";
import { cn } from "../../ui/cn.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";
import { MemoryBar } from "../../ui/data/MemoryBar.tsx";
import { Chip } from "../../ui/status/Chip.tsx";
import { toneText } from "../../ui/tone.ts";
import { deviceHolders, deviceUsage, usageTone } from "./hardware.ts";

type DeviceCellProps = {
  readonly device: DeviceSummary;
  readonly kind: "gpu" | "cpu";
  /// Anchors the popover to the cell's right edge, for the last column.
  readonly alignEnd?: boolean;
};

export function DeviceCell({
  device,
  kind,
  alignEnd = false,
}: DeviceCellProps) {
  const { t } = useTranslation();
  const tipId = useId();
  const usage = deviceUsage(device);
  const percent = Math.round(usage.percent);
  const tone = toneText({ tone: usageTone(usage.percent) });
  const name =
    kind === "gpu" ? shortDeviceName(device.name) : t("band.hostMemory");
  const holders = deviceHolders(device);
  const usageText = t("band.usage", {
    percent,
    used: formatBytes(usage.used),
    total: formatBytes(usage.total),
    pledged: formatBytes(usage.pledgedBeyondUsed),
  });

  return (
    <div
      tabIndex={0}
      role="group"
      aria-label={`${device.id} ${name}`}
      aria-describedby={tipId}
      className="group/device relative min-w-0 bg-device -outline-offset-2"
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
          label={usageText}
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
      <div
        id={tipId}
        role="tooltip"
        className={cn(
          "text-xs text-body max-md:hidden md:invisible md:absolute md:top-full md:z-20 md:mt-0.5 md:w-64 md:max-w-[calc(100vw-2rem)] md:border md:border-line-strong md:bg-raised md:px-3 md:py-2 md:group-hover/device:visible md:group-focus-visible/device:visible",
          alignEnd ? "md:right-0" : "md:left-0",
        )}
      >
        <p className="flex flex-wrap items-center gap-x-1 font-semibold text-ink">
          <DeviceLabel device={{ id: device.id }} /> · {device.name}
        </p>
        <p className="text-soft">{usageText}</p>
        {holders.length === 0 ? (
          <p className="text-soft md:mt-1.5">{t("band.noHolders")}</p>
        ) : (
          <ul aria-label={t("band.holders")} className="md:mt-1.5">
            {holders.map((r) => (
              <li key={r.service} className="flex min-w-0 items-center gap-2">
                <span className="truncate font-mono">{r.service}</span>
                {r.elastic && <Chip tone="accent">{t("band.elastic")}</Chip>}
                <span className="ml-auto font-mono text-soft tabular-nums">
                  {formatBytes(r.bytes)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

const GIB = 1024 ** 3;
