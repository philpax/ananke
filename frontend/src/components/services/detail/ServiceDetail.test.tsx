// Checks that the detail view places the panels that depend on the kind of
// service. What each panel shows is tested beside the panel.

import { screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { installLiveFakes, renderLive } from "../../../test/renderLive.tsx";
import { ServiceDetail } from "./ServiceDetail.tsx";

// uPlot reads `matchMedia` on import, which jsdom lacks.
vi.mock("../../ui/chart/Chart.tsx", () => ({ Chart: () => null }));

beforeEach(installLiveFakes);
afterEach(() => vi.unstubAllGlobals());

function renderDetail(detail: ReturnType<typeof serviceDetail>) {
  renderLive(<ServiceDetail name={detail.name} summary={undefined} />, {
    detail,
  });
}

describe("ServiceDetail", () => {
  it("shows a command service's declared limits in a Model panel", () => {
    renderDetail(
      serviceDetail({
        template: "command",
        max_input_tokens: 114688,
        max_tokens: 16384,
      }),
    );
    expect(screen.getByRole("heading", { name: "Model" })).toBeInTheDocument();
    expect(screen.getByText("114,688 tokens")).toBeInTheDocument();
    expect(screen.getByText("16,384 tokens")).toBeInTheDocument();
  });

  it("shows a service's aliases", () => {
    renderDetail(serviceDetail({ aliases: [{ name: "agent", listed: true }] }));
    expect(
      screen.getByRole("heading", { name: "Aliases" }),
    ).toBeInTheDocument();
    expect(screen.getByText("agent")).toBeInTheDocument();
  });

  it("has no Model panel for a service without limits or a GGUF", () => {
    renderDetail(serviceDetail({ template: "command" }));
    expect(
      screen.queryByRole("heading", { name: "Model" }),
    ).not.toBeInTheDocument();
  });
});
