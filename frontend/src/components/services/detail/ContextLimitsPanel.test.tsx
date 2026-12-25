import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { ContextLimitsPanel } from "./ContextLimitsPanel.tsx";

describe("ContextLimitsPanel", () => {
  it("shows both declared limits", () => {
    render(
      <ContextLimitsPanel
        detail={serviceDetail({ max_input_tokens: 114688, max_tokens: 16384 })}
      />,
    );
    expect(screen.getByText("Max input")).toBeInTheDocument();
    expect(screen.getByText("114,688 tokens")).toBeInTheDocument();
    expect(screen.getByText("Max output")).toBeInTheDocument();
    expect(screen.getByText("16,384 tokens")).toBeInTheDocument();
  });

  it("omits an undeclared limit", () => {
    render(
      <ContextLimitsPanel detail={serviceDetail({ max_tokens: 16384 })} />,
    );
    expect(screen.queryByText("Max input")).not.toBeInTheDocument();
    expect(screen.getByText("16,384 tokens")).toBeInTheDocument();
  });

  it("renders nothing when neither is declared", () => {
    const { container } = render(
      <ContextLimitsPanel detail={serviceDetail()} />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});
