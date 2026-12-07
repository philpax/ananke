import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { LogToolbar } from "./LogToolbar.tsx";

function renderToolbar(fixed: boolean) {
  render(
    <LogToolbar
      stream="all"
      onStream={() => {}}
      search=""
      onSearch={() => {}}
      runIds={[]}
      run={null}
      onRun={() => {}}
      fixed={fixed}
      pinned
      onFollow={() => {}}
    />,
  );
}

describe("LogToolbar", () => {
  it("offers follow on a rolling range", () => {
    renderToolbar(false);
    expect(screen.getByRole("button", { name: "follow" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("jumps to the end on a fixed range instead", () => {
    renderToolbar(true);
    expect(
      screen.getByRole("button", { name: "jump to end" }),
    ).toBeInTheDocument();
  });
});
