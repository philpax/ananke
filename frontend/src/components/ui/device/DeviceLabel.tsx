// One device's identity as a label: the cpu or gpu glyph, the gpu's index
// as a subscript, and the raw id for screen readers. The glyph sits on the
// label's midline with the subscript hanging below it, so it never shifts
// when a subscript is absent; both carry the accent. The caller pushes the
// device down as a structured reference and the label looks nothing up;
// given a name, hovering shows "id - name" as the tooltip. The sr-only span
// carries the id, so a control built around the label keeps its name.

import { cn } from "../cn.ts";
import { Icon } from "../icon/Icon.tsx";
import { parseDeviceId } from "./deviceId.ts";

type DeviceLabelProps = {
  /// The device's id, and its display name when the caller has one. The
  /// name feeds the hover tooltip only; the label never resolves it.
  readonly device: { readonly id: string; readonly name?: string };
  readonly className?: string;
};

export function DeviceLabel({ device, className }: DeviceLabelProps) {
  const { id, name } = device;
  const parsed = parseDeviceId(id);
  if (parsed === undefined) {
    return <span className={cn("whitespace-nowrap", className)}>{id}</span>;
  }
  return (
    <span
      title={name ? `${id} - ${name}` : undefined}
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
