import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useSteppedNow } from "./useTimeRange.ts";

const STEP = 30_000;

describe("useSteppedNow", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("moves on at each step of the clock, whenever it was mounted", () => {
    vi.setSystemTime(10 * STEP + 1_000);
    const { result } = renderHook(() => useSteppedNow(STEP));
    expect(result.current).toBe(10 * STEP);

    act(() => vi.advanceTimersByTime(STEP - 1_001));
    expect(result.current).toBe(10 * STEP);
    act(() => vi.advanceTimersByTime(1));
    expect(result.current).toBe(11 * STEP);
    act(() => vi.advanceTimersByTime(STEP));
    expect(result.current).toBe(12 * STEP);
  });

  it("stands still while it is not active", () => {
    vi.setSystemTime(10 * STEP);
    const { result } = renderHook(() => useSteppedNow(STEP, false));
    act(() => vi.advanceTimersByTime(5 * STEP));
    expect(result.current).toBe(10 * STEP);
    expect(vi.getTimerCount()).toBe(0);
  });
});
