import { describe, expect, it } from "vitest";

import { groupByPath } from "../../../api/serviceGroups.ts";
import { service } from "../../../test/renderLive.tsx";
import {
  itemForService,
  parseCollapsed,
  resolveGrouping,
  toggled,
  visibleItems,
} from "./listGrouping.ts";

const deep = service("deep", "idle", { group: "A/B/C" });
const grouped = [service("top", "idle", { group: "A" }), deep, service("x")];

describe("resolveGrouping", () => {
  it("prefers groups until the operator chooses the state", () => {
    expect(resolveGrouping(null, grouped)).toBe("group");
    expect(resolveGrouping("bogus", grouped)).toBe("group");
    expect(resolveGrouping("state", grouped)).toBe("state");
  });

  it("falls back to the state when no service has a group", () => {
    expect(resolveGrouping(null, [service("x")])).toBe("state");
    expect(resolveGrouping("group", [service("x")])).toBe("state");
  });
});

describe("parseCollapsed", () => {
  it("reads stored paths and ignores anything else", () => {
    expect([...parseCollapsed('["A","A/B",3]')]).toEqual(["A", "A/B"]);
    expect(parseCollapsed(null).size).toBe(0);
    expect(parseCollapsed("{}").size).toBe(0);
    expect(parseCollapsed("not json").size).toBe(0);
  });
});

describe("toggled", () => {
  it("adds a missing path and removes a present one", () => {
    expect([...toggled(new Set(["A"]), "B")]).toEqual(["A", "B"]);
    expect([...toggled(new Set(["A", "B"]), "A")]).toEqual(["B"]);
  });
});

describe("visibleItems", () => {
  it("skips what a collapsed group holds but keeps its header", () => {
    const groups = groupByPath(grouped);
    expect(visibleItems(groups, new Set())).toEqual([
      "group:A",
      "service:top",
      "group:A/B",
      "group:A/B/C",
      "service:deep",
      "group:",
      "service:x",
    ]);
    expect(visibleItems(groups, new Set(["A/B", ""]))).toEqual([
      "group:A",
      "service:top",
      "group:A/B",
      "group:",
    ]);
  });
});

describe("itemForService", () => {
  it("is the row, or the outermost collapsed header around it", () => {
    expect(itemForService(deep, new Set())).toBe("service:deep");
    expect(itemForService(deep, new Set(["A/B/C", "A/B"]))).toBe("group:A/B");
    expect(itemForService(service("x"), new Set([""]))).toBe("group:");
  });
});
