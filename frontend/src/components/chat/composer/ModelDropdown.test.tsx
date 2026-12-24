import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ServiceSummary } from "../../../api/client.ts";
import { service } from "../../../test/renderLive.tsx";
import { ModelDropdown } from "./ModelDropdown.tsx";

function open(models: readonly ServiceSummary[]) {
  const onSelect = vi.fn();
  render(<ModelDropdown models={models} selected={null} onSelect={onSelect} />);
  fireEvent.click(screen.getByRole("button"));
  const filter = screen.getByRole("textbox", { name: "Filter models…" });
  return { onSelect, filter };
}

const names = () =>
  screen.getAllByRole("button").map((button) => button.textContent);

const grouped = [
  service("loose", "running"),
  service("base", "running", { group: "Qwen4" }),
  service("long", "idle", { group: "Qwen4/Long context" }),
  service("muse", "idle", { group: "Muse" }),
];

describe("ModelDropdown", () => {
  it("shows the models under their groups, with ungrouped ones last", () => {
    open(grouped);
    expect(names()).toEqual(["muse", "base", "long", "loose"]);
    expect(screen.getByRole("group", { name: "Qwen4" })).toContainElement(
      screen.getByRole("group", { name: "Qwen4/Long context" }),
    );
    expect(screen.getByText("Ungrouped")).toBeVisible();
  });

  it("picks the first match shown on Enter", () => {
    const { onSelect, filter } = open(grouped);
    fireEvent.change(filter, { target: { value: "o" } });
    expect(names()).toEqual(["long", "loose"]);
    expect(screen.queryByText("Muse")).not.toBeInTheDocument();
    fireEvent.keyDown(filter, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("long");
  });

  it("closes on Escape without picking", () => {
    const { onSelect, filter } = open(grouped);
    fireEvent.keyDown(filter, { key: "Escape" });
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("stays a plain list when no model has a group", () => {
    open([service("b", "running"), service("a", "idle")]);
    expect(names()).toEqual(["b", "a"]);
    expect(screen.queryByText("Ungrouped")).not.toBeInTheDocument();
    expect(screen.getByText("a")).toHaveClass("truncate");
  });

  it("shows a model's state and that it is unlisted inside its group", () => {
    open([
      service("base", "running", { group: "Qwen4" }),
      service("hidden", "disabled", {
        group: "Qwen4",
        listed: false,
        disabled_reason: "launch_failed",
      }),
    ]);
    const group = within(screen.getByRole("group", { name: "Qwen4" }));
    const hidden = within(group.getByRole("button", { name: /hidden/ }));
    expect(hidden.getByText("unlisted")).toBeInTheDocument();
    expect(hidden.getByTitle("disabled · launch failed")).toBeInTheDocument();
    const base = within(group.getByRole("button", { name: /base/ }));
    expect(base.queryByText("unlisted")).not.toBeInTheDocument();
    expect(base.getByTitle("running")).toBeInTheDocument();
  });

  it("marks an unlisted selection while the list is closed", () => {
    const models = [
      service("alpha"),
      service("beta", "idle", { listed: false }),
    ];
    const { rerender } = render(
      <ModelDropdown models={models} selected="beta" onSelect={vi.fn()} />,
    );
    expect(screen.getByText("unlisted")).toBeInTheDocument();
    rerender(
      <ModelDropdown models={models} selected="alpha" onSelect={vi.fn()} />,
    );
    expect(screen.queryByText("unlisted")).not.toBeInTheDocument();
  });
});
