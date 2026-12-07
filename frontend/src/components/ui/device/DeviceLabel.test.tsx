import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { DeviceLabel } from "./DeviceLabel.tsx";

describe("DeviceLabel", () => {
  it("renders the gpu glyph with the index as a subscript", () => {
    const { container } = render(<DeviceLabel id="gpu:3" />);
    expect(screen.getByText("gpu:3")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(1);
    expect(container.querySelector("sub")?.textContent).toBe("3");
  });

  it("renders the cpu glyph without a subscript", () => {
    const { container } = render(<DeviceLabel id="cpu" />);
    expect(screen.getByText("cpu")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(1);
    expect(container.querySelector("sub")).toBeNull();
  });

  it("falls back to the raw id for anything unparseable", () => {
    const { container } = render(<DeviceLabel id="gpu:abc" />);
    expect(screen.getByText("gpu:abc")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(0);
  });
});
