// The band's left end: the mark and wordmark, and the theme toggle. On
// narrow screens it is the band's single row; `summary` slots in after
// the toggle there.

import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";

import { useDaemonBuild } from "../../../api/live/useLive.ts";
import { Icon } from "../../ui/icon/Icon.tsx";
import { ThemeToggle } from "../../ui/theme/ThemeToggle.tsx";

type BandIdentityProps = {
  /// The narrow-screen resource summary; hidden from `md` up.
  readonly summary?: ReactNode;
};

export function BandIdentity({ summary }: BandIdentityProps) {
  const { t } = useTranslation();
  const build = useDaemonBuild();
  return (
    <div className="flex min-h-touch min-w-0 items-center gap-0.5 px-2.5 py-1 md:w-nav md:shrink-0 md:gap-1 md:border-r-2 md:border-line-strong md:bg-selected-soft/20 md:px-3.5 md:py-2">
      <div
        className="flex min-w-0 items-center gap-2 text-accent"
        title={build === null ? undefined : t("shell.build", { build })}
      >
        <Icon name="mark" className="size-5 md:size-6.5" />
        <span className="font-mono text-lg leading-none font-bold max-[22.5rem]:sr-only md:text-xl">
          ananke
        </span>
      </div>
      <ThemeToggle className="max-md:size-touch" />
      {summary !== undefined && (
        <div className="ml-auto flex shrink-0 md:hidden">{summary}</div>
      )}
    </div>
  );
}
