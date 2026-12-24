import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { ServiceFailureEntry } from "../../api/client.ts";
import { StatsCharts } from "./StatsCharts.tsx";

// uPlot reads `matchMedia` on import, which jsdom lacks.
vi.mock("../ui/chart/Chart.tsx", () => ({ Chart: () => <p>drawn</p> }));

/// The errors chart when nothing but `failures` happened in the range.
function errorsChart(...kinds: readonly ServiceFailureEntry["kind"][]) {
  const { unmount } = render(
    <StatsCharts
      buckets={[]}
      failures={kinds.map((kind) => ({
        service: "demo",
        at_ms: 30_000,
        kind,
        message: "",
      }))}
      restarts={[]}
      gpuMemory={[]}
      hostMemory={[]}
      sinceMs={0}
      endMs={60_000}
      bucketMs={10_000}
    />,
  );
  const panel = screen
    .getByRole("heading", { name: "Errors, failed starts, and restarts" })
    .closest("section");
  const text = within(panel!).queryByText("drawn") ? "drawn" : "empty";
  unmount();
  return text;
}

describe("the errors chart", () => {
  it("is drawn for a failed start on its own", () => {
    expect(errorsChart("health_timeout")).toBe("drawn");
  });

  it("is empty when all there is are failures it does not show", () => {
    expect(errorsChart()).toBe("empty");
    expect(errorsChart("crashed", "auto_restart_loop")).toBe("empty");
    expect(errorsChart("exit_unconfirmed")).toBe("empty");
  });
});
