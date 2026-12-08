import { screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { installLiveFakes, renderLive } from "../../../test/renderLive.tsx";
import { PlacementPanel } from "./PlacementPanel.tsx";

describe("PlacementPanel", () => {
  beforeEach(() => {
    installLiveFakes();
  });
  afterEach(() => vi.unstubAllGlobals());

  it("shows a tensor split's constraints and the preview verdict", () => {
    renderLive(
      <PlacementPanel
        detail={serviceDetail({
          placement: {
            policy: "gpu-only",
            gpu_allow: [0, 1],
            gpu_headroom_bytes: 0,
            split: { mode: "tensor", tensor_split_weights: [1, 2] },
            allocation: { kind: "estimated" },
          },
          placement_preview: {
            devices: [
              {
                device: "gpu:0",
                bytes: 1024 ** 3,
                max_bytes: 1024 ** 3,
                used_by_others_bytes: 0,
                total_bytes: 8 * 1024 ** 3,
              },
            ],
            verdict: {
              kind: "needs_eviction",
              shortfalls: [
                {
                  device: "gpu:0",
                  available_bytes: 1,
                  requested_bytes: 2,
                },
              ],
            },
            expert_offload_bytes: 0,
            expert_offload_layers: 0,
          },
        })}
      />,
    );
    expect(screen.getByText("by tensor")).toBeInTheDocument();
    expect(screen.getByText("0: 1 · 1: 2")).toBeInTheDocument();
    expect(screen.getByText("0, 1")).toBeInTheDocument();
    expect(screen.queryByText("needs eviction")).not.toBeInTheDocument();
    expect(screen.getByText("gpu:0")).toBeInTheDocument();
    expect(screen.getByText("1.00 GiB / 8.00 GiB")).toHaveClass("text-danger");
  });

  it("names each device that falls short", () => {
    renderLive(
      <PlacementPanel
        detail={serviceDetail({
          placement_preview: {
            devices: [],
            verdict: {
              kind: "does_not_fit",
              shortfalls: [
                {
                  device: "cpu",
                  requested_bytes: 2 * 1024 ** 3,
                  available_bytes: 1024 ** 3,
                },
              ],
            },
            expert_offload_bytes: 0,
            expert_offload_layers: 0,
          },
        })}
      />,
    );
    expect(
      screen.getByText("cpu: needs 2.00 GiB, has 1.00 GiB"),
    ).toBeInTheDocument();
  });

  it("lists the pledge and override with the constraints, above the preview", () => {
    renderLive(
      <PlacementPanel
        detail={serviceDetail({
          current_allocation: { "gpu:0": 512 },
          placement_override: { "gpu:1": 256 },
          placement_preview: {
            devices: [],
            verdict: { kind: "fits" },
            expert_offload_bytes: 0,
            expert_offload_layers: 0,
          },
        })}
      />,
    );
    const pledge = screen.getByText("gpu:0 512.0 MiB");
    const override = screen.getByText("gpu:1 256.0 MiB");
    const preview = screen.getByText(
      "No placement is possible under current conditions.",
    );
    const before = (a: HTMLElement, b: HTMLElement) =>
      (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
    expect(before(pledge, override)).toBe(true);
    expect(before(override, preview)).toBe(true);
  });
});
