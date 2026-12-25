// The ages of failures and events keep up with the clock on their own. The
// parts are rendered apart, because a parent that renders again hides an age
// that does not: the React Compiler keeps what depends on nothing new.

import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { serviceDetail } from "../../../../test/fixtures.ts";
import { HistoryRows } from "./HistoryRows.tsx";
import { LastError } from "./LastError.tsx";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const MINUTE_MS = 60_000;

describe("an age", () => {
  it("grows in the banner", () => {
    const error = {
      at_ms: Date.now() - 3 * MINUTE_MS,
      kind: "exited_early",
      message: "the process exited with code 1",
    } as const;
    render(<LastError detail={serviceDetail({ last_error: error })} />);
    expect(screen.getByText(/^3m ago · /)).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(2 * MINUTE_MS));
    expect(screen.getByText(/^5m ago · /)).toBeInTheDocument();
  });

  it("grows in a history, from the first second", () => {
    vi.setSystemTime(new Date("2026-12-24T12:00:00.900Z"));
    const rows = [0, 5 * MINUTE_MS].map((age) => ({
      atMs: Date.now() - age,
      type: "crashed",
      summary: "",
    }));
    render(<HistoryRows rows={rows} />);
    expect(screen.getByText("0s ago")).toBeInTheDocument();
    expect(screen.getByText("5m ago")).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(MINUTE_MS));
    expect(screen.getByText("1m ago")).toBeInTheDocument();
    expect(screen.getByText("6m ago")).toBeInTheDocument();
  });
});
