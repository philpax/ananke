// One device's identity as a label: the cpu or gpu glyph, the gpu's index
// as a subscript, and the raw id for screen readers. The glyph sits on the
// label's midline with the subscript hanging below it, so the glyph never
// shifts when a subscript is absent; both carry the accent. The sr-only
// span carries the id, so a control built around the label keeps an
// accessible name without repeating it.

import { cn } from "../cn.ts";
import { Icon } from "../icon/Icon.tsx";
import { parseDeviceId } from "./deviceId.ts";

type DeviceLabelProps = {
  readonly id: string;
  readonly className?: string;
};

export function DeviceLabel({ id, className }: DeviceLabelProps) {
  const parsed = parseDeviceId(id);
  if (parsed === undefined) {
    return <span className={cn("whitespace-nowrap", className)}>{id}</span>;
  }
  return (
    <span
      className={cn(
        "inline-flex items-center whitespace-nowrap text-accent",
        className,
      )}
    >
      <span className="sr-only">{id}</span>
      <Icon name={parsed.kind} size="3.5" />
      {parsed.kind === "gpu" ? (
        <sub className="self-end leading-none">{parsed.index}</sub>
      ) : null}
    </span>
  );
}
