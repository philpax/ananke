// The logs viewer's controls: the stream, run, and search filters and the
// follow toggle. Wraps onto several rows on a phone. The window's status
// lives in LogStatusBar below the list.

import { useTranslation } from "react-i18next";

import { Button } from "../ui/button/Button.tsx";
import { Select } from "../ui/form/Select.tsx";
import { SegmentedToggle } from "../ui/form/SegmentedToggle.tsx";
import { TextInput } from "../ui/form/TextInput.tsx";
import type { StreamFilter } from "./logFilter.ts";

export function LogToolbar({
  stream,
  onStream,
  search,
  onSearch,
  runIds,
  run,
  onRun,
  fixed,
  pinned,
  onFollow,
}: {
  readonly stream: StreamFilter;
  readonly onStream: (stream: StreamFilter) => void;
  readonly search: string;
  readonly onSearch: (search: string) => void;
  readonly runIds: readonly number[];
  readonly run: number | null;
  readonly onRun: (run: number | null) => void;
  /// A fixed range does not follow; the button jumps to the end instead.
  readonly fixed: boolean;
  readonly pinned: boolean;
  readonly onFollow: () => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-line px-4 py-2">
      <SegmentedToggle<StreamFilter>
        label={t("logs.streamFilter")}
        options={STREAMS.map((s) => ({ label: t(`logs.${s}`), value: s }))}
        selected={stream}
        onChange={onStream}
      />
      {runIds.length > 1 && (
        <Select
          size="sm"
          aria-label={t("logs.runFilter")}
          className="text-xs"
          value={run ?? ""}
          onChange={(e) =>
            onRun(e.target.value ? Number(e.target.value) : null)
          }
        >
          <option value="">{t("logs.allRuns")}</option>
          {runIds.map((r) => (
            <option key={r} value={r}>
              {t("logs.run", { value: r })}
            </option>
          ))}
        </Select>
      )}
      <TextInput
        type="search"
        size="sm"
        aria-label={t("logs.searchLabel")}
        placeholder={t("logs.search")}
        value={search}
        onChange={(e) => onSearch(e.target.value)}
        className="min-w-0 flex-1 text-xs max-md:order-last max-md:basis-full"
      />
      <Button
        tone={pinned ? "primary" : "neutral"}
        size="sm"
        aria-pressed={pinned}
        onClick={onFollow}
      >
        {t(fixed ? "logs.jumpToEnd" : "logs.follow")}
      </Button>
    </div>
  );
}

const STREAMS: readonly StreamFilter[] = [
  "all",
  "stdout",
  "stderr",
  "combined",
  "daemon",
];
