// The errors chart follows what happens while the page is open.

import { act, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type {
  DaemonEvent,
  ServiceFailureEntry,
} from "../../../../api/client.ts";
import { useEventInvalidation } from "../../../../api/live/invalidation.ts";
import { eventsQuery } from "../../../../api/live/resources.ts";
import { installLiveFakes, renderLive } from "../../../../test/renderLive.tsx";
import { useResolvedRange } from "../../../ui/form/useTimeRange.ts";
import { ServiceHistory } from "./ServiceHistory.tsx";

// uPlot reads `matchMedia` on import, which jsdom lacks. The chart's series are
// its errors, failed starts, and restarts, after the timestamps.
vi.mock("../../../ui/chart/Chart.tsx", () => ({
  Chart: ({
    data,
    series,
    xMax,
  }: {
    data: (number | null)[][];
    series: readonly { label: string }[];
    xMax: number;
  }) =>
    series.map(({ label }, i) => {
      const drawn = data[i + 1]?.filter(
        (n, at) => n !== null && n > 0 && (data[0]?.[at] ?? 0) < xMax,
      );
      return <p key={label}>{`${label}: ${drawn?.length ?? 0}`}</p>;
    }),
}));

/// A daemon that has recorded `failures`, asked as the client would ask it.
function answerWith(failures: readonly ServiceFailureEntry[]) {
  vi.stubGlobal(
    "fetch",
    vi.fn((input: string) => {
      const url = new URL(input, "http://test");
      if (url.pathname !== "/api/failures") return new Promise(() => {});
      const until = Number(url.searchParams.get("until") ?? Date.now());
      return Promise.resolve(
        Response.json({ failures: failures.filter((f) => f.at_ms <= until) }),
      );
    }),
  );
}

function Page() {
  useEventInvalidation();
  const range = { kind: "rolling", preset: "5m" } as const;
  return (
    <ServiceHistory
      name="demo"
      range={range}
      resolved={useResolvedRange(range)}
      onRangeChange={() => {}}
    />
  );
}

beforeEach(() => {
  installLiveFakes();
  vi.useFakeTimers();
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("the errors chart", () => {
  it("shows a failed start as soon as it happens", async () => {
    // Just after a step of the range, so that the next one is far off.
    vi.setSystemTime(new Date("2026-12-24T12:00:01Z"));
    const failures: ServiceFailureEntry[] = [];
    answerWith(failures);
    const { client } = renderLive(<Page />);
    const publish = (events: readonly DaemonEvent[]) =>
      act(async () => {
        client.setQueryData(eventsQuery.queryKey, { since_ms: 0, events });
        await vi.advanceTimersByTimeAsync(10);
      });
    await publish([]);
    expect(screen.getByText("Failed starts: 0")).toBeInTheDocument();

    await act(() => vi.advanceTimersByTimeAsync(1_000));
    const failure = {
      service: "demo",
      at_ms: Date.now(),
      kind: "exited_early",
      message: "the process exited with code 1",
    } as const;
    failures.push(failure);
    await publish([{ type: "start_failed", ...failure }]);
    expect(screen.getByText("Failed starts: 1")).toBeInTheDocument();
  });
});
