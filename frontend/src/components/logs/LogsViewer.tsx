// A service's logs over the shared time range: the newest page over HTTP,
// then, for a rolling range, a follow on the live socket. A fixed range
// shows that window without following. Scrolling to the top fetches older
// lines a page at a time.

import { useCallback, useEffect, useState } from "react";
import { useTranslation } from "react-i18next";

import { useLogWindow } from "../../api/logs/useLogWindow.ts";
import { useStickToBottom } from "../../hooks/useStickToBottom.ts";
import { EmptyState } from "../ui/feedback/EmptyState.tsx";
import { Message } from "../ui/feedback/Message.tsx";
import { logWindowFor, type TimeRange } from "../ui/form/timeRange.ts";
import { LogRow } from "./LogRow.tsx";
import { LogStatusBar } from "./LogStatusBar.tsx";
import { LogToolbar } from "./LogToolbar.tsx";
import { filterLines, type StreamFilter } from "./logFilter.ts";

export function LogsViewer({
  name,
  range,
}: {
  readonly name: string;
  readonly range: TimeRange;
}) {
  const { t } = useTranslation();
  const win = useLogWindow(name, logWindowFor(range));
  const [stream, setStream] = useState<StreamFilter>("all");
  const [search, setSearch] = useState("");
  const [run, setRun] = useState<number | null>(null);

  const runIds = [...new Set(win.lines.map((l) => l.run_id))].sort(
    (a, b) => b - a,
  );
  const lines = filterLines(win.lines, stream, run, search);

  // Stick to the bottom as lines arrive while pinned there; scrolling up
  // detaches, and scrolling back down or Follow re-attaches.
  const { scrollRef, onScroll, pinned, scrollToBottom } =
    useStickToBottom(lines);
  const onListScroll = () => {
    onScroll();
    computeVisible();
    if (scrollRef.current?.scrollTop === 0 && win.hasOlder) win.loadOlder();
  };

  // The status bar reports the rows actually in view, so the range is
  // measured from the scroll container rather than derived from the
  // filters. Row rects descend the list, so both bounds binary-search.
  const [visible, setVisible] = useState<{ from: number; to: number } | null>(
    null,
  );
  const computeVisible = useCallback(() => {
    const el = scrollRef.current;
    const rows = el
      ? Array.from(el.children).filter(
          (c): c is HTMLElement =>
            c instanceof HTMLElement && c.tagName === "DIV",
        )
      : [];
    const clear = () => setVisible((v) => (v === null ? v : null));
    if (el === null || lines.length === 0 || rows.length === 0) {
      clear();
      return;
    }
    const { top, bottom } = el.getBoundingClientRect();
    let first = rows.length;
    {
      let lo = 0;
      let hi = rows.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (rows[mid]!.getBoundingClientRect().bottom > top) hi = mid;
        else lo = mid + 1;
      }
      first = lo;
    }
    let last = -1;
    {
      let lo = -1;
      let hi = rows.length - 1;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (rows[mid]!.getBoundingClientRect().top < bottom) lo = mid;
        else hi = mid - 1;
      }
      last = lo;
    }
    if (first > last) {
      clear();
      return;
    }
    setVisible((v) =>
      v !== null && v.from === first + 1 && v.to === last + 1
        ? v
        : { from: first + 1, to: last + 1 },
    );
  }, [scrollRef, lines]);
  useEffect(() => {
    computeVisible();
  }, [lines, computeVisible]);

  return (
    <div className="flex h-96 flex-col">
      <LogToolbar
        fixed={range.kind === "fixed"}
        stream={stream}
        onStream={setStream}
        search={search}
        onSearch={setSearch}
        runIds={runIds}
        run={run}
        onRun={setRun}
        pinned={pinned}
        onFollow={scrollToBottom}
      />
      <div
        ref={scrollRef}
        onScroll={onListScroll}
        className="min-h-0 flex-1 overflow-auto px-4 py-2 font-mono text-xs"
      >
        {win.hasOlder && !win.loading && (
          <button
            type="button"
            onClick={win.loadOlder}
            disabled={win.loadingOlder}
            className="mb-1 text-muted hover:text-ink disabled:opacity-40"
          >
            {win.loadingOlder ? t("logs.loadingOlder") : t("logs.loadOlder")}
          </button>
        )}
        {win.loading ? (
          <Message kind="loading" />
        ) : win.error ? (
          <Message kind="error" text={win.error.message} />
        ) : lines.length === 0 ? (
          <EmptyState message={t("logs.emptyState")} />
        ) : (
          lines.map((line) => (
            <LogRow
              key={`${line.run_id}:${line.seq}`}
              line={line}
              search={search}
            />
          ))
        )}
      </div>
      <LogStatusBar
        status={{
          fixed: range.kind === "fixed",
          skipped: win.skipped,
          truncated: win.truncated,
          total: lines.length,
          visible,
          from: win.lines[0]?.timestamp_ms ?? null,
          to: win.lines.at(-1)?.timestamp_ms ?? null,
        }}
      />
    </div>
  );
}
