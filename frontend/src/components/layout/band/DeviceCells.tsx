// The band's device cells: host memory followed by the GPUs, as one linear
// row of equal-width tiles that scrolls horizontally once they overflow.

import { useTranslation } from "react-i18next";

import { cn } from "../../ui/cn.ts";
import { Message } from "../../ui/feedback/Message.tsx";
import { DeviceCell } from "./DeviceCell.tsx";
import { type BandDevices } from "./hardware.ts";

type DeviceCellsProps = {
  readonly devices: BandDevices;
  readonly pending: boolean;
  readonly error: string | undefined;
  /// The live connection is down, so these are the last known figures.
  readonly stale: boolean;
};

export function DeviceCells({
  devices,
  pending,
  error,
  stale,
}: DeviceCellsProps) {
  const { t } = useTranslation();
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

  return (
    <div
      role="group"
      aria-label={t("band.cells")}
      className={cn(
        "flex overflow-x-auto bg-sunken md:size-full md:max-w-band-cells",
        stale && "opacity-60",
      )}
    >
      {cpu === undefined ? null : (
        <div className="grid w-[16rem] shrink-0 border-r border-line">
          <DeviceCell device={cpu} kind="cpu" />
        </div>
      )}
      {gpus.map((d, i) => (
        <div
          key={d.id}
          className="grid w-[16rem] shrink-0 border-r border-line"
        >
          <DeviceCell device={d} kind="gpu" alignEnd={i === gpus.length - 1} />
        </div>
      ))}
    </div>
  );
}
