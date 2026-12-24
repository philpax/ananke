import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { LogStatusBar, type LogStatus } from "./LogStatusBar.tsx";

function renderBar(status: Partial<LogStatus>) {
  render(
    <LogStatusBar
      status={{
        fixed: false,
        skipped: 0,
        truncated: false,
        total: 10,
        visible: { from: 2, to: 5 },
        from: 1_700_000_000_000,
        to: 1_700_000_060_000,
        ...status,
      }}
    />,
  );
}

describe("LogStatusBar", () => {
  it("shows the window cut and the span the loaded lines cover", () => {
    renderBar({});
    expect(screen.getByText("showing 2-5 of 10 lines")).toBeInTheDocument();
    expect(screen.getByText(/–/)).toBeInTheDocument();
  });

  it("names a fixed range and flags delivery warnings", () => {
    renderBar({ fixed: true, skipped: 2, truncated: true });
    expect(screen.getByText("selected range")).toBeInTheDocument();
    expect(screen.getByText(/dropped/)).toBeInTheDocument();
    expect(screen.getByText(/scroll to load/)).toBeInTheDocument();
  });

  it("stays quiet about the window when nothing loaded", () => {
    renderBar({ total: 0, visible: null, from: null, to: null });
    expect(screen.queryByText(/showing/)).not.toBeInTheDocument();
    expect(screen.queryByText(/–/)).not.toBeInTheDocument();
  });
});
