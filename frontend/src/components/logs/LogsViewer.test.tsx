// Container output arrives on a third stream. These check that the viewer
// treats it as its own thing: `all` includes it, `stdout` does not sweep it
// up, and it renders under its own marker rather than being mistaken for
// the child's stdout.

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { LogLine } from "../../api/client.ts";
import { LogRow } from "./LogRow.tsx";
import { filterLines } from "./logFilter.ts";

function line(stream: string, text: string, run_id = 1, seq = 1): LogLine {
  return { timestamp_ms: 1_700_000_000_000, stream, line: text, run_id, seq };
}

const buffer: readonly LogLine[] = [
  line("stdout", "child stdout", 1, 1),
  line("stderr", "child stderr", 1, 2),
  line("combined", "container output", 2, 3),
];

describe("logs_viewer_filters_and_labels_combined", () => {
  it("includes every stream under `all`", () => {
    expect(filterLines(buffer, "all", null, "")).toHaveLength(3);
  });

  it("selects only container output under `combined`", () => {
    const out = filterLines(buffer, "combined", null, "");
    expect(out).toHaveLength(1);
    expect(out[0]!.line).toBe("container output");
  });

  it("does not fold container output into stdout or stderr", () => {
    expect(filterLines(buffer, "stdout", null, "")).toEqual([buffer[0]]);
    expect(filterLines(buffer, "stderr", null, "")).toEqual([buffer[1]]);
  });

  it("composes with the run and search filters", () => {
    expect(filterLines(buffer, "combined", 2, "")).toHaveLength(1);
    expect(filterLines(buffer, "combined", 1, "")).toHaveLength(0);
    expect(filterLines(buffer, "all", null, "CONTAINER")).toHaveLength(1);
  });

  it("labels each stream distinctly", () => {
    render(<LogRow line={line("combined", "container output")} search="" />);
    expect(screen.getByText("combined")).toBeInTheDocument();
    expect(screen.queryByText("out")).not.toBeInTheDocument();
    expect(screen.queryByText("err")).not.toBeInTheDocument();
  });

  it("marks what the daemon said about a run, and says who said it", () => {
    const verdict = line("daemon", "health_timeout: not healthy in 180s");
    expect(filterLines([...buffer, verdict], "daemon", null, "")).toEqual([
      verdict,
    ]);
    const { container } = render(<LogRow line={verdict} search="" />);
    expect(screen.getByText("daemon")).toBeInTheDocument();
    expect(container.querySelector(".text-danger")).not.toBeNull();
  });

  it("keeps the neutral container marker away from the error styling", () => {
    // A container's merged output carries ordinary informational lines, so
    // it must not read as a problem the way stderr does.
    const { container: combined } = render(
      <LogRow line={line("combined", "loading")} search="" />,
    );
    expect(combined.querySelector(".text-danger")).toBeNull();

    const { container: err } = render(
      <LogRow line={line("stderr", "boom")} search="" />,
    );
    expect(err.querySelector(".text-danger")).not.toBeNull();
  });
});
