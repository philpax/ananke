import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { service } from "../../../test/renderLive.tsx";
import { ModelDropdown } from "./ModelDropdown.tsx";

const models = [service("alpha"), service("beta", "idle", { listed: false })];

function renderDropdown(selected: string) {
  render(
    <ModelDropdown models={models} selected={selected} onSelect={vi.fn()} />,
  );
}

describe("ModelDropdown", () => {
  it("offers an unlisted service and marks it", () => {
    renderDropdown("alpha");
    fireEvent.click(screen.getByRole("button", { name: "alpha" }));
    const beta = screen.getByRole("button", { name: /^beta/ });
    expect(within(beta).getByText("unlisted")).toBeInTheDocument();
    const alpha = screen.getByRole("button", { name: "alpha" });
    expect(within(alpha).queryByText("unlisted")).not.toBeInTheDocument();
  });

  it("marks the selected service while the list is closed", () => {
    renderDropdown("beta");
    expect(screen.getByText("unlisted")).toBeInTheDocument();
  });
});
