// Regenerating types makes a new backend field typed; it does not make it
// visible. These check the runtime facts reach the new section.

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { RuntimeStatePanel } from "./RuntimeStatePanel.tsx";

describe("RuntimeStatePanel", () => {
  it("shows the process, run sequence, and private port", () => {
    render(
      <RuntimeStatePanel detail={serviceDetail({ pid: 4242, run_id: 3 })} />,
    );
    expect(screen.getByText("4242")).toBeInTheDocument();
    expect(screen.getByText("3")).toBeInTheDocument();
    expect(screen.getByText(":48202")).toBeInTheDocument();
  });

  it("shows container identity only while a container is running", () => {
    const { rerender } = render(
      <RuntimeStatePanel
        detail={serviceDetail({
          container: {
            runtime: "podman",
            image: "ghcr.io/ggml-org/llama.cpp:server-cuda",
            network: "host",
            container_id: "abcdef0123456789abcdef",
            container_name: "ananke-ninfer-42",
          },
        })}
      />,
    );
    expect(
      screen.getByText("podman · ghcr.io/ggml-org/llama.cpp:server-cuda"),
    ).toBeInTheDocument();
    expect(screen.getByText("host")).toBeInTheDocument();
    // The ID is abbreviated the way both runtimes display it.
    expect(screen.getByText("abcdef012345")).toBeInTheDocument();
    expect(screen.getByText("ananke-ninfer-42")).toBeInTheDocument();

    rerender(
      <RuntimeStatePanel
        detail={serviceDetail({
          container: {
            runtime: "docker",
            image: "ninfer:local",
            network: "bridge",
          },
        })}
      />,
    );
    expect(screen.queryByText("Container ID")).not.toBeInTheDocument();
  });

  it("says what a persistent service waits for before it returns", () => {
    const { rerender } = render(
      <RuntimeStatePanel
        detail={serviceDetail({ return_wait: { kind: "on_demand_loaded" } })}
      />,
    );
    expect(
      screen.getByText("once no on-demand service is loaded"),
    ).toBeInTheDocument();

    const until_ms = Date.UTC(2026, 11, 24, 12);
    rerender(
      <RuntimeStatePanel
        detail={serviceDetail({ return_wait: { kind: "delay", until_ms } })}
      />,
    );
    expect(
      screen.getByText(`not before ${new Date(until_ms).toLocaleString()}`),
    ).toBeInTheDocument();

    rerender(<RuntimeStatePanel detail={serviceDetail()} />);
    expect(screen.queryByText("Returns")).not.toBeInTheDocument();
  });

  it("labels a fixed private port", () => {
    render(
      <RuntimeStatePanel
        detail={serviceDetail({ command: { private_port_fixed: true } })}
      />,
    );
    expect(screen.getByText(":48202 (fixed)")).toBeInTheDocument();
  });
});
