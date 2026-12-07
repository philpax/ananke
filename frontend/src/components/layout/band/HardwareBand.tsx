// The strip across the top of every page: the daemon's identity and every
// device's memory. On narrow screens the cells fold behind a one-line
// summary. The band owns the top safe-area inset, since nothing sits above
// it.
//
// It does not clip its overflow: a cell's holder list hangs below it over
// the page.

import { useId, useRef, useState, type KeyboardEvent } from "react";

import { useDevices } from "../../../api/hooks.ts";
import { useLiveStatus } from "../../../api/live/useLive.ts";
import { cn } from "../../ui/cn.ts";
import { BandIdentity } from "./BandIdentity.tsx";
import { BandSummary } from "./BandSummary.tsx";
import { DeviceCells } from "./DeviceCells.tsx";
import { bandSummary, splitDevices } from "./hardware.ts";

export function HardwareBand({ className }: { readonly className?: string }) {
  const devices = useDevices();
  const stale = useLiveStatus() === "reconnecting";
  const [expanded, setExpanded] = useState(false);
  const panelId = useId();
  const summaryRef = useRef<HTMLButtonElement>(null);

  const split = splitDevices(devices.data ?? []);

  function onKeyDown(event: KeyboardEvent) {
    if (event.key !== "Escape" || !expanded) return;
    setExpanded(false);
    summaryRef.current?.focus();
  }

  return (
    <header
      onKeyDown={onKeyDown}
      className={cn(
        "border-b-2 border-line-strong bg-hero pt-[env(safe-area-inset-top)] md:flex md:h-[calc(var(--spacing-band)+env(safe-area-inset-top))] md:items-stretch",
        className,
      )}
    >
      <BandIdentity
        summary={
          <BandSummary
            ref={summaryRef}
            summary={bandSummary(split)}
            expanded={expanded}
            onToggle={() => setExpanded(!expanded)}
            controls={panelId}
          />
        }
      />
      <div
        id={panelId}
        className={cn(
          "max-md:flex max-md:max-h-[44dvh] max-md:flex-col max-md:gap-2.5 max-md:overflow-auto max-md:border-t max-md:border-line max-md:px-3 max-md:pt-2.5 max-md:pb-3 md:flex md:min-w-0 md:flex-1",
          !expanded && "max-md:hidden",
        )}
      >
        <DeviceCells
          devices={split}
          pending={devices.isPending}
          error={devices.error?.message}
          stale={stale}
        />
      </div>
    </header>
  );
}
