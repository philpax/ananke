import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { DeviceLabel } from "./DeviceLabel.tsx";

describe("DeviceLabel", () => {
  it("renders the gpu glyph with the index as a subscript", () => {
    const { container } = render(<DeviceLabel device={{ id: "gpu:3" }} />);
    expect(screen.getByText("gpu:3")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(1);
    expect(container.querySelector("sub")?.textContent).toBe("3");
  });

  it("renders the cpu glyph without a subscript", () => {
    const { container } = render(<DeviceLabel device={{ id: "cpu" }} />);
    expect(screen.getByText("cpu")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(1);
    expect(container.querySelector("sub")).toBeNull();
  });

  it("falls back to the raw id for anything unparseable", () => {
    const { container } = render(<DeviceLabel device={{ id: "gpu:abc" }} />);
    expect(screen.getByText("gpu:abc")).toBeInTheDocument();
    expect(container.querySelectorAll("svg")).toHaveLength(0);
  });

  it("shows the id and name as a hover tooltip when given a name", () => {
    const { container } = render(
      <DeviceLabel device={{ id: "gpu:3", name: "RTX 5090" }} />,
    );
    expect(container.querySelector("[title]")?.getAttribute("title")).toBe(
      "gpu:3 - RTX 5090",
    );
  });

  it("shows no tooltip without a name", () => {
    const { container } = render(<DeviceLabel device={{ id: "gpu:3" }} />);
    expect(container.querySelector("[title]")).toBeNull();
  });
});
