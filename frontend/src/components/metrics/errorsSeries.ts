// The series of the errors chart, in the column order of `toErrorsData`. The
// stats view and the service detail draw the same chart. A failed start is
// neither red nor amber, so it stands apart from the errors and restarts that
// tend to surround it.

import type { TFunction } from "i18next";

import type { ChartSeries } from "../ui/chart/Chart.tsx";

export function errorsSeries(t: TFunction): readonly ChartSeries[] {
  return [
    { label: t("stats.errors"), color: "danger", fill: true },
    { label: t("stats.failedStarts"), color: "series-2", fill: true },
    { label: t("stats.restarts"), color: "warn", fill: true },
  ];
}
