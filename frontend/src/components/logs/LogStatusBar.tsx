// The logs viewer's status bar: the window the filters cut from the loaded
// lines, the span those lines cover, and any delivery warnings. It sits
// below the list so the toolbar stays about controls alone.

import { useTranslation } from "react-i18next";

import { formatTimestamp } from "../../util.ts";

export type LogStatus = {
  /// A fixed range shows a selected window and does not follow.
  readonly fixed: boolean;
  readonly skipped: number;
  readonly truncated: boolean;
  readonly total: number;
  /// The first and last rendered row in view, 1-based; null when no row is.
  readonly visible: { readonly from: number; readonly to: number } | null;
  /// Timestamps of the first and last loaded lines, null when none.
  readonly from: number | null;
  readonly to: number | null;
};

export function LogStatusBar({ status }: { readonly status: LogStatus }) {
  const { t } = useTranslation();
  // Nothing loaded, filtered, or in view: the bar would be an empty strip.
  const empty =
    !status.fixed &&
    status.from === null &&
    status.to === null &&
    status.skipped === 0 &&
    !status.truncated &&
    status.visible === null;
  if (empty) return null;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-line px-4 py-1.5 text-xs text-muted">
      {status.fixed && <span>{t("logs.selectedRange")}</span>}
      {status.from !== null && status.to !== null && (
        <span>
          {t("logs.span", {
            from: formatTimestamp(status.from),
            to: formatTimestamp(status.to),
          })}
        </span>
      )}
      {status.skipped > 0 && (
        <span className="text-warn">
          {t("logs.dropped", { value: status.skipped })}
        </span>
      )}
      {status.truncated && (
        <span className="text-warn">{t("logs.truncated")}</span>
      )}
      {status.visible !== null && (
        <span className="ml-auto">
          {t("logs.window", {
            from: status.visible.from,
            to: status.visible.to,
            total: status.total,
          })}
        </span>
      )}
    </div>
  );
}
