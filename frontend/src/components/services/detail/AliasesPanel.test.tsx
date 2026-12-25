import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { serviceDetail } from "../../../test/fixtures.ts";
import { AliasesPanel } from "./AliasesPanel.tsx";

describe("AliasesPanel", () => {
  it("shows each alias with its request fields and whether it is listed", () => {
    render(
      <AliasesPanel
        detail={serviceDetail({
          aliases: [
            { name: "agent", listed: true },
            {
              name: "fast",
              listed: false,
              set_params: { reasoning_effort: "low", top_k: 1 },
            },
          ],
        })}
      />,
    );
    const [agent, fast] = screen.getAllByRole("listitem");
    expect(within(agent!).getByText("agent")).toBeInTheDocument();
    expect(within(agent!).queryByText("unlisted")).not.toBeInTheDocument();
    expect(within(fast!).getByText("fast")).toBeInTheDocument();
    expect(within(fast!).getByText("unlisted")).toBeInTheDocument();
    expect(within(fast!).getByText("reasoning_effort")).toBeInTheDocument();
    expect(within(fast!).getByText('"low"')).toBeInTheDocument();
    expect(within(fast!).getByText("1")).toBeInTheDocument();
  });

  it("renders nothing for a service without aliases", () => {
    const { container } = render(<AliasesPanel detail={serviceDetail()} />);
    expect(container).toBeEmptyDOMElement();
  });
});
