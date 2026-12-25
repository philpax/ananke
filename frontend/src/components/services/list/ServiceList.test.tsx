import { act, fireEvent, screen, within } from "@testing-library/react";
import { Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  installLiveFakes,
  renderLive,
  service,
} from "../../../test/renderLive.tsx";
import { ServiceList } from "./ServiceList.tsx";

beforeEach(() => {
  installLiveFakes();
  localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

const services = [
  service("qwen", "running", { description: "Code model" }),
  service("bge", "idle", { modality: "embedding" }),
  service("llama", "idle", { listed: false }),
  service("broken", "disabled", {
    disabled_reason: "oom",
    fit_verdict: { kind: "does_not_fit", shortfalls: [] },
  }),
];

function renderList(route = "/") {
  return renderLive(<ServiceList selected={undefined} />, {
    route,
    services,
  });
}

describe("ServiceList", () => {
  it("groups services by state", () => {
    renderList();
    const idle = screen.getByRole("list", { name: "idle" });
    expect(within(idle).getAllByRole("listitem")).toHaveLength(2);
    expect(
      screen
        .getByRole("list", { name: "running" })
        .compareDocumentPosition(idle),
    ).toBe(Node.DOCUMENT_POSITION_FOLLOWING);
  });

  it("shows a disabled service's reason instead of its fit verdict", () => {
    renderList();
    const row = within(screen.getByRole("list", { name: "disabled" }));
    expect(row.getByText("out of memory")).toBeInTheDocument();
    expect(row.queryByText("won't fit")).not.toBeInTheDocument();
  });

  it("shows an unlisted service and marks it", () => {
    renderList();
    const marked = screen
      .getAllByRole("listitem")
      .filter((row) => within(row).queryByText("unlisted") !== null);
    expect(marked).toHaveLength(1);
    expect(
      within(marked[0]!).getByRole("link", { name: "llama" }),
    ).toBeInTheDocument();
  });

  it("filters by search and favourites", () => {
    renderList();
    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search services" }),
      {
        target: { value: "code" },
      },
    );
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByRole("link", { name: "qwen" })).toBeInTheDocument();

    fireEvent.change(
      screen.getByRole("searchbox", { name: "Search services" }),
      {
        target: { value: "" },
      },
    );
    act(() => screen.getByRole("button", { name: "Favourite llama" }).click());
    act(() =>
      screen.getByRole("checkbox", { name: "Favourites only" }).click(),
    );
    expect(screen.getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByRole("link", { name: "llama" })).toBeInTheDocument();
  });

  it("has one tab stop that the arrow keys move", () => {
    renderList();
    const links = screen.getAllByRole("link");
    expect(links.filter((l) => l.tabIndex === 0)).toHaveLength(1);
    const first = links[0]!;
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowDown" });
    expect(document.activeElement).toBe(links[1]);
    expect(links[1]).toHaveAttribute("tabindex", "0");
    fireEvent.keyDown(links[1]!, { key: "End" });
    expect(document.activeElement).toBe(links.at(-1));
  });

  it("navigates on a plain row click, and the controls do not", () => {
    renderLive(
      <>
        <ServiceList selected={undefined} />
        <Routes>
          <Route path="/services/qwen" element={<p>probe</p>} />
        </Routes>
      </>,
      { route: "/", services },
    );
    act(() => screen.getByRole("button", { name: "Favourite qwen" }).click());
    expect(screen.queryByText("probe")).not.toBeInTheDocument();

    const row = screen.getByRole("link", { name: "qwen" }).closest("li");
    act(() => row?.click());
    expect(screen.getByText("probe")).toBeInTheDocument();
  });

  it("colour-codes the memory that won't fit instead of badgeing it", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("tight", "idle", {
          footprint_devices: [
            { device: "cpu", bytes: 1024 },
            { device: "gpu:0", bytes: 2048 },
          ],
          fit_verdict: {
            kind: "does_not_fit",
            shortfalls: [
              {
                device: "gpu:0",
                available_bytes: 1024,
                requested_bytes: 2048,
              },
            ],
          },
        }),
      ],
    });
    const row = screen.getByRole("link", { name: "tight" }).closest("li");
    expect(screen.queryByText("won't fit")).not.toBeInTheDocument();
    expect(screen.queryByText("needs eviction")).not.toBeInTheDocument();

    const gpu = within(row ?? document.body).getByText("gpu:0");
    const gpuEntry = gpu.parentElement?.parentElement ?? document.body;
    expect(gpuEntry).toHaveClass("text-danger");
    const cpu = within(row ?? document.body).getByText("cpu");
    const cpuEntry = cpu.parentElement?.parentElement ?? document.body;
    expect(cpuEntry).not.toHaveClass("text-danger");
  });

  it("describes a row's verdict only when the service cannot start freely", () => {
    renderLive(<ServiceList selected={undefined} />, {
      route: "/",
      services: [
        service("fitting", "idle", { fit_verdict: { kind: "fits" } }),
        service("evicting", "idle", {
          fit_verdict: { kind: "needs_eviction", shortfalls: [] },
        }),
        service("blocked", "idle", {
          fit_verdict: { kind: "does_not_fit", shortfalls: [] },
        }),
      ],
    });
    const row = (name: string) => screen.getByRole("link", { name });
    expect(row("fitting")).not.toHaveAccessibleDescription();
    expect(row("evicting")).toHaveAccessibleDescription("needs eviction");
    expect(row("blocked")).toHaveAccessibleDescription(
      "No placement is possible under current conditions.",
    );
    expect(screen.getAllByText("needs eviction")).toHaveLength(1);
  });

  it("carries the time range into service links", () => {
    renderList("/?range=6h");
    expect(screen.getByRole("link", { name: "qwen" })).toHaveAttribute(
      "href",
      "/services/qwen?range=6h",
    );
  });
});
