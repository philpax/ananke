// The band's device cells: host memory followed by the GPUs, as one linear
// row of equal-width tiles that scrolls horizontally once they overflow.
//
// The holder tooltips hang in an overlay outside that scroll container.
// Inside it, a tooltip would be clipped at the band's bottom edge, and its
// box below the row would give the scroller vertical overflow; the overlay
// anchors to the panel instead and shifts by the row's scrollLeft.

import { useId, useState } from "react";
import { useTranslation } from "react-i18next";

import { formatBytes } from "../../../util.ts";
import { reservationName } from "../../events/eventSummary.ts";
import { cn } from "../../ui/cn.ts";
import { DeviceLabel } from "../../ui/device/DeviceLabel.tsx";
import { Message } from "../../ui/feedback/Message.tsx";
import { DeviceCell } from "./DeviceCell.tsx";
import { deviceHolders, deviceUsage, type BandDevices } from "./hardware.ts";

type DeviceCellsProps = {
  readonly devices: BandDevices;
  readonly pending: boolean;
  readonly error: string | undefined;
  /// The live connection is down, so these are the last known figures.
  readonly stale: boolean;
};

/// Each tile is 16 rem wide, and the tooltip is the same width, so a
/// tooltip sits exactly over its tile's column.
const TILE_REM = 16;

export function DeviceCells({
  devices,
  pending,
  error,
  stale,
}: DeviceCellsProps) {
  const { t } = useTranslation();
  const uid = useId();
  const [active, setActive] = useState<number | null>(null);
  const [scrollLeft, setScrollLeft] = useState(0);
  const { gpus, cpu } = devices;
  const empty = gpus.length === 0 && cpu === undefined;
  if (empty) {
    return (
      <div className="flex items-center md:px-3.5">
        {pending ? (
          <Message kind="loading" />
        ) : error !== undefined ? (
          <Message kind="error" text={error} />
        ) : (
          <Message kind="empty" text={t("band.noDevices")} />
        )}
      </div>
    );
  }

  const cells = [
    ...(cpu === undefined ? [] : [{ device: cpu, kind: "cpu" as const }]),
    ...gpus.map((device) => ({ device, kind: "gpu" as const })),
  ];

  return (
    <>
      <div
        role="group"
        aria-label={t("band.cells")}
        onScroll={(e) => setScrollLeft(e.currentTarget.scrollLeft)}
        className={cn(
          "flex overflow-x-auto overflow-y-clip bg-sunken md:size-full",
          stale && "opacity-60",
        )}
      >
        {cells.map((cell, i) => (
          <div
            key={cell.device.id}
            onMouseEnter={() => setActive(i)}
            onMouseLeave={() => setActive((a) => (a === i ? null : a))}
            onFocus={() => setActive(i)}
            onBlur={() => setActive((a) => (a === i ? null : a))}
            className="grid w-[16rem] shrink-0 border-r border-line"
          >
            <DeviceCell
              device={cell.device}
              kind={cell.kind}
              describedBy={`${uid}-tip-${i}`}
            />
          </div>
        ))}
      </div>
      {cells.map((cell, i) => {
        const usage = deviceUsage(cell.device);
        const holders = deviceHolders(cell.device);
        return (
          <div
            key={cell.device.id}
            id={`${uid}-tip-${i}`}
            role="tooltip"
            style={{ left: `calc(${i * TILE_REM}rem - ${scrollLeft}px)` }}
            className={cn(
              "text-xs text-body max-md:hidden md:absolute md:top-full md:z-20 md:mt-0.5 md:w-64 md:max-w-[calc(100vw-2rem)] md:border md:border-line-strong md:bg-raised md:px-3 md:py-2",
              active === i ? "md:visible" : "md:invisible",
            )}
          >
            <p className="flex flex-wrap items-center gap-x-1 font-semibold text-ink">
              <DeviceLabel device={{ id: cell.device.id }} /> ·{" "}
              {cell.device.name}
            </p>
            <p className="text-soft">
              {t("band.usage", {
                percent: Math.round(usage.percent),
                used: formatBytes(usage.used),
                total: formatBytes(usage.total),
                pledged: formatBytes(usage.pledgedBeyondUsed),
              })}
            </p>
            {holders.length === 0 ? (
              <p className="text-soft md:mt-1.5">{t("band.noHolders")}</p>
            ) : (
              <ul aria-label={t("band.holders")} className="md:mt-1.5">
                {holders.map((r) => (
                  <li
                    key={r.service}
                    className="flex min-w-0 items-center gap-2"
                  >
                    <span className="truncate font-mono">
                      {r.reservation == null
                        ? r.service
                        : reservationName(r.reservation, r.label, t)}
                    </span>
                    {r.reservation != null && (
                      <span className="shrink-0 text-accent">
                        {t("band.reserved")}
                      </span>
                    )}
                    {r.elastic && (
                      <span className="shrink-0 text-accent">
                        {t("band.elastic")}
                      </span>
                    )}
                    <span className="ml-auto shrink-0 font-mono text-soft tabular-nums">
                      {formatBytes(r.bytes)}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        );
      })}
    </>
  );
}
