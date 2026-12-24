import { describe, expect, it } from "vitest";

import { service } from "../test/renderLive.tsx";
import {
  UNGROUPED,
  enclosingPaths,
  groupByPath,
  hasGroups,
  servicesInOrder,
  type ServiceGroup,
} from "./serviceGroups.ts";

/// The tree as indented lines, so a test reads like the UI.
function outline(groups: readonly ServiceGroup[], indent = ""): string[] {
  return groups.flatMap((g) => [
    `${indent}${g.path === UNGROUPED ? "(none)" : g.name} ${g.running}/${g.total}`,
    ...g.services.map((s) => `${indent}- ${s.name}`),
    ...outline(g.groups, `${indent}  `),
  ]);
}

const services = [
  service("loose", "running"),
  service("deep", "running", { group: "Qwen4/Long context/Experimental" }),
  service("long", "idle", { group: "Qwen4/Long context" }),
  service("base", "running", { group: "Qwen4" }),
  service("muse", "starting", { group: "Muse/Long context" }),
];

describe("groupByPath", () => {
  it("nests groups, sorts them by name, and puts ungrouped services last", () => {
    expect(outline(groupByPath(services))).toEqual([
      "Muse 0/1",
      "  Long context 0/1",
      "  - muse",
      "Qwen4 2/3",
      "- base",
      "  Long context 1/2",
      "  - long",
      "    Experimental 1/1",
      "    - deep",
      "(none) 1/1",
      "- loose",
    ]);
  });

  it("keeps the incoming order within a group", () => {
    const [group] = groupByPath([
      service("z", "idle", { group: "A" }),
      service("a", "idle", { group: "A" }),
    ]);
    expect(group?.services.map((s) => s.name)).toEqual(["z", "a"]);
  });

  it("keeps groups of one name apart when their parents differ", () => {
    const paths = groupByPath(services).flatMap((g) =>
      g.groups.map((inner) => inner.path),
    );
    expect(paths).toEqual(["Muse/Long context", "Qwen4/Long context"]);
  });

  it("leaves out the ungrouped group when every service has one", () => {
    const groups = groupByPath([service("a", "idle", { group: "A" })]);
    expect(groups.map((g) => g.path)).toEqual(["A"]);
  });
});

describe("servicesInOrder", () => {
  it("lists services top to bottom as the groups show them", () => {
    expect(servicesInOrder(groupByPath(services)).map((s) => s.name)).toEqual([
      "muse",
      "base",
      "long",
      "deep",
      "loose",
    ]);
  });
});

describe("enclosingPaths", () => {
  it("names every group around a service, outermost first", () => {
    expect(
      enclosingPaths(service("a", "idle", { group: "Qwen4/Long context" })),
    ).toEqual(["Qwen4", "Qwen4/Long context"]);
    expect(enclosingPaths(service("a"))).toEqual([UNGROUPED]);
  });
});

describe("hasGroups", () => {
  it("is true once any service names a group", () => {
    expect(hasGroups(services)).toBe(true);
    expect(hasGroups([service("a", "idle", { group: null })])).toBe(false);
  });
});
