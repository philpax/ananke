// A labelled figure: a muted label over a mono value, optionally with a
// unit. `xl` is the summary-stat size.

import type { ReactNode } from "react";

import { cn } from "../cn.ts";

type StatProps = {
  readonly label: ReactNode;
  readonly value: ReactNode;
  readonly unit?: string;
  readonly size?: "sm" | "xl";
  readonly className?: string;
};

export function Stat({
  label,
  value,
  unit,
  size = "sm",
  className,
}: StatProps) {
  return (
    <div className={cn("@container", className)}>
      <div className="text-xs text-muted">{label}</div>
      <div
        className={cn(
          "mt-0.5 font-mono text-ink",
          // The cell can be narrower than the widest value, so the value
          // steps down with the cell's own width rather than the viewport's.
          size === "xl"
            ? "text-sm @min-[5.5rem]:text-base @min-[7rem]:text-xl"
            : "text-sm",
        )}
      >
        {value}
        {unit && <span className="ml-0.5 text-muted">{unit}</span>}
      </div>
    </div>
  );
}
