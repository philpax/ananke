// What the service detail leads with while something is wrong: what happened,
// when, why, and, if the daemon has given up, that it did and what to do about
// it. An icon and the heading say so as well as the colour. The pane shows it
// in a live region, where its age would be announced again and again.

import { useId } from "react";
import { useTranslation } from "react-i18next";

import type { ServiceDetail } from "../../../../api/client.ts";
import { formatTimestamp, relativeTime } from "../../../../util.ts";
import { cn } from "../../../ui/cn.ts";
import { useSteppedNow } from "../../../ui/form/useTimeRange.ts";
import { Icon } from "../../../ui/icon/Icon.tsx";
import { needsAttention } from "../../../ui/status/stateTone.ts";
import { toneBox } from "../../../ui/tone.ts";
import { problemHeading, problemTone } from "./problems.ts";

export function LastError({ detail }: { readonly detail: ServiceDetail }) {
  const { t } = useTranslation();
  const headingId = useId();
  const now = useSteppedNow(1_000);
  const error = detail.last_error;
  const tone = problemTone(detail);
  return (
    <section
      aria-labelledby={headingId}
      className={cn("flex gap-3 px-4 py-3", toneBox({ tone }))}
    >
      <Icon name={tone === "danger" ? "alert" : "disable"} size="5" />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <h2 id={headingId} className="text-sm font-semibold">
            {problemHeading(detail, t)}
          </h2>
          {error != null && (
            <time
              aria-live="off"
              dateTime={new Date(error.at_ms).toISOString()}
              className="font-mono text-xs text-soft tabular-nums"
            >
              {t("serviceDetail.failedAt", {
                ago: relativeTime(error.at_ms, now),
                time: formatTimestamp(error.at_ms),
              })}
            </time>
          )}
        </div>
        {error != null && (
          <p className="text-sm wrap-anywhere text-ink">{error.message}</p>
        )}
        {detail.state === "disabled" && needsAttention(detail) && (
          <p className="text-sm text-body first-letter:uppercase">
            {error?.consequence != null && `${error.consequence}. `}
            {t("serviceDetail.enableToRetry")}
          </p>
        )}
      </div>
    </section>
  );
}
