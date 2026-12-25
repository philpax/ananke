// Which panels the detail view has: those that depend on the kind of service,
// what it leads with when something is wrong, and where a service's past
// failures go once nothing is. What each panel shows is tested beside the
// panel.

import { act, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type {
  FailureEvent,
  RestartEvent,
  ServiceDetail as Detail,
} from "../../../api/client.ts";
import { serviceDetail } from "../../../test/fixtures.ts";
import { installLiveFakes, renderLive } from "../../../test/renderLive.tsx";
import { ServiceDetail } from "./ServiceDetail.tsx";

// uPlot reads `matchMedia` on import, which jsdom lacks.
vi.mock("../../ui/chart/Chart.tsx", () => ({ Chart: () => null }));

beforeEach(installLiveFakes);
afterEach(() => vi.unstubAllGlobals());

const HOUR_MS = 3_600_000;
const now = Date.now();
const latest: FailureEvent = {
  at_ms: now - 2 * HOUR_MS,
  kind: "exited_early",
  message: "the process exited with code 1",
  run_id: 2,
};
const earlier: FailureEvent = {
  at_ms: now - 3 * HOUR_MS,
  kind: "health_timeout",
  message: "the health check did not pass",
  run_id: 1,
};
const restarted: RestartEvent = {
  at_ms: now - 4 * HOUR_MS,
  trigger: "ttft_stall",
  detail: "no response for 300s",
};

function renderDetail(overrides: Partial<Detail>) {
  const detail = serviceDetail(overrides);
  return renderLive(<ServiceDetail name={detail.name} summary={undefined} />, {
    detail,
  });
}

/// The headings of the pane's panels, in document order.
const headings = () =>
  screen.getAllByRole("heading", { level: 2 }).map((h) => h.textContent);

describe("ServiceDetail", () => {
  it("shows a command service's declared limits in a Model panel", () => {
    renderDetail({
      template: "command",
      max_input_tokens: 114688,
      max_tokens: 16384,
    });
    expect(screen.getByRole("heading", { name: "Model" })).toBeInTheDocument();
    expect(screen.getByText("114,688 tokens")).toBeInTheDocument();
    expect(screen.getByText("16,384 tokens")).toBeInTheDocument();
  });

  it("shows a service's aliases", () => {
    renderDetail({ aliases: [{ name: "agent", listed: true }] });
    expect(
      screen.getByRole("heading", { name: "Aliases" }),
    ).toBeInTheDocument();
    expect(screen.getByText("agent")).toBeInTheDocument();
  });

  it("has no Model panel for a service without limits or a GGUF", () => {
    renderDetail({ template: "command" });
    expect(
      screen.queryByRole("heading", { name: "Model" }),
    ).not.toBeInTheDocument();
  });
});

describe("a service that is failing", () => {
  it("leads with the last error and when it happened", () => {
    renderDetail({
      state: "idle",
      last_error: latest,
      recent_failures: [latest, earlier],
      recent_restarts: [restarted],
    });
    expect(headings().slice(0, 4)).toEqual([
      "Last error: exited while starting",
      "Earlier failures",
      "Recent auto-restarts",
      "Placement",
    ]);
    const lead = within(
      screen.getByRole("region", { name: "Last error: exited while starting" }),
    );
    expect(lead.getByText("the process exited with code 1")).toBeVisible();
    expect(lead.getByText(/^2h ago · /)).toHaveAttribute(
      "datetime",
      new Date(latest.at_ms).toISOString(),
    );
    // It is not listed a second time among the earlier ones.
    expect(screen.getAllByText(latest.message)).toHaveLength(1);
    expect(screen.getByText(earlier.message)).toBeVisible();
    expect(screen.getByText("no response for 300s")).toBeVisible();
  });

  it("says that the daemon disabled it, and what undoes that", () => {
    const gaveUp = {
      ...latest,
      consequence: "disabled after 3 failed starts within 30m",
    };
    renderDetail({
      state: "disabled",
      disabled_reason: "launch_failed",
      last_error: gaveUp,
      recent_failures: [gaveUp],
    });
    const lead = screen.getByRole("region", {
      name: "Disabled after failed starts",
    });
    expect(lead).toHaveClass("text-danger");
    expect(within(lead).getByText(latest.message)).toBeVisible();
    expect(lead).toHaveTextContent(
      "disabled after 3 failed starts within 30m. It stays disabled until you enable it.",
    );
    expect(headings()).not.toContain("Earlier failures");
  });

  it("announces a failure that happens while the page is open", async () => {
    const { client, container } = renderDetail({ state: "starting" });
    // Only a region that was there before is announced when it fills.
    const region = container.querySelector("[aria-live=polite]");
    expect(region).toBeEmptyDOMElement();
    await act(async () => {
      client.setQueryData(
        ["service-detail", "muse-glimmer"],
        serviceDetail({ state: "failed", last_error: latest }),
      );
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(region).toHaveTextContent("Last error: exited while starting");
    expect(region).toHaveTextContent(latest.message);
    // The age of the error changes all the time, which is no news.
    expect(within(region as HTMLElement).getByText(/ago/)).toHaveAttribute(
      "aria-live",
      "off",
    );
  });

  it("says so even without a stored reason", () => {
    renderDetail({ state: "disabled", disabled_reason: "auto_restart_loop" });
    expect(headings()[0]).toBe("Disabled after repeated auto-restarts");
    expect(
      screen.getByText("It stays disabled until you enable it."),
    ).toBeVisible();
  });

  it("is neutral, and names the operator, once an operator disabled it", () => {
    renderDetail({
      state: "disabled",
      disabled_reason: "user_disabled",
      last_error: latest,
    });
    const lead = screen.getByRole("region", {
      name: "Disabled by an operator · last error: exited while starting",
    });
    expect(lead).not.toHaveClass("text-danger");
    expect(lead).not.toHaveTextContent("until you enable it");
  });
});

describe("a service with nothing wrong", () => {
  it("keeps recovered failures with the rest of its history", () => {
    renderDetail({ recent_failures: [latest, earlier] });
    const shown = headings();
    expect(shown[0]).toBe("Placement");
    expect(shown.indexOf("Recent failures")).toBe(
      shown.indexOf("Recent events") - 1,
    );
    expect(screen.getByText(latest.message)).toBeVisible();
  });

  it("shows no list when there is nothing to list", () => {
    renderDetail({ state: "disabled", disabled_reason: "user_disabled" });
    expect(headings()[0]).toBe("Placement");
    expect(headings()).not.toContain("Recent failures");
    expect(headings()).not.toContain("Recent auto-restarts");
  });
});
