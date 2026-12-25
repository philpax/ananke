// Regenerating types makes a new backend field typed; it does not make it
// visible. These check that a command service's settings actually reach the
// panel, and that the container and port facts now live elsewhere.

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { ConfigurationPanel } from "./ConfigurationPanel.tsx";

describe("ConfigurationPanel", () => {
  it("leaves a native service without container or port rows", () => {
    render(<ConfigurationPanel detail={serviceDetail()} />);
    expect(screen.getByText("llama-cpp")).toBeInTheDocument();
    expect(screen.getByText("8000")).toBeInTheDocument();
    expect(screen.queryByText("Container runtime")).not.toBeInTheDocument();
    expect(screen.queryByText(":48202")).not.toBeInTheDocument();
  });

  it("says whether the model list includes the service", () => {
    const { rerender } = render(
      <ConfigurationPanel detail={serviceDetail()} />,
    );
    expect(screen.getByText("listed")).toBeInTheDocument();
    rerender(<ConfigurationPanel detail={serviceDetail({ listed: false })} />);
    expect(screen.getByText("unlisted, reachable by name")).toBeInTheDocument();
  });

  it("shows the group a service is in, and no row without one", () => {
    const { rerender } = render(
      <ConfigurationPanel
        detail={serviceDetail({ group: "Qwen4 35B/Long context" })}
      />,
    );
    expect(screen.getByText("Qwen4 35B / Long context")).toBeInTheDocument();
    rerender(<ConfigurationPanel detail={serviceDetail()} />);
    expect(screen.queryByText("Group")).not.toBeInTheDocument();
  });

  it("shows a command service's settings", () => {
    render(
      <ConfigurationPanel
        detail={serviceDetail({
          template: "command",
          openai_compat: false,
          command: {
            upstream_model: "flux",
            shutdown_command: ["comfy", "stop"],
            private_port_fixed: true,
            workdir: "/srv/comfy",
          },
        })}
      />,
    );
    expect(screen.getByText("not available")).toBeInTheDocument();
    expect(screen.getByText("flux")).toBeInTheDocument();
    expect(screen.getByText("/srv/comfy")).toBeInTheDocument();
    expect(screen.getByText("comfy stop")).toBeInTheDocument();
    expect(screen.queryByText(":48202 (fixed)")).not.toBeInTheDocument();
  });

  it("says when the service is unloaded, if ever", () => {
    const { rerender } = render(
      <ConfigurationPanel
        detail={serviceDetail({ idle_timeout_ms: 90_000 })}
      />,
    );
    expect(screen.getByText("1m30s")).toBeInTheDocument();
    rerender(
      <ConfigurationPanel detail={serviceDetail({ idle_timeout_ms: null })} />,
    );
    expect(
      screen.getByText("never (until its memory is needed)"),
    ).toBeInTheDocument();
    rerender(
      <ConfigurationPanel
        detail={serviceDetail({ lifecycle: "persistent" })}
      />,
    );
    expect(screen.getByText("never (persistent)")).toBeInTheDocument();
  });
});
