// A bordered surface, optionally headed by a `SectionHeading` row.

import type { ReactNode } from "react";

import { cn } from "../cn.ts";
import { SectionHeading } from "./SectionHeading.tsx";

type PanelProps = {
  readonly as?: "section" | "div";
  readonly heading?: ReactNode;
  readonly actions?: ReactNode;
  readonly padding?: "none" | "md";
  readonly className?: string;
  readonly children: ReactNode;
};

export function Panel({
  as: Tag = "section",
  heading,
  actions,
  padding = "md",
  className,
  children,
}: PanelProps) {
  return (
    <Tag className={cn("flex flex-col border border-line bg-panel", className)}>
      {heading !== undefined && (
        <SectionHeading
          actions={actions}
          className="flex min-h-control-lg items-center border-b border-line bg-panel-head px-4 py-1.5"
        >
          {heading}
        </SectionHeading>
      )}
      {padding === "md" ? (
        <div className="flex flex-1 flex-col p-4">{children}</div>
      ) : (
        children
      )}
    </Tag>
  );
}
