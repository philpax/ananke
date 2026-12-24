// The list's rules for configured groups: whether they show in place of the
// state groups, which are collapsed, and what the arrow keys move through.

import {
  enclosingPaths,
  hasGroups,
  type ServiceGroup,
} from "../../../api/serviceGroups.ts";
import type { ServiceSummary } from "../../../api/client.ts";

export type Grouping = "group" | "state";

export const GROUPINGS: readonly Grouping[] = ["group", "state"];

/// How to group the list: the operator's stored choice, or configured groups
/// until they make one. Without any groups there is only the state to go by.
export function resolveGrouping(
  stored: string | null,
  services: readonly ServiceSummary[],
): Grouping {
  return hasGroups(services) && stored !== "state" ? "group" : "state";
}

/// Stored paths of collapsed groups, checked: anything but an array of
/// strings is treated as none.
export function parseCollapsed(raw: string | null): ReadonlySet<string> {
  try {
    const value: unknown = JSON.parse(raw ?? "[]");
    return new Set(
      Array.isArray(value) ? value.filter((v) => typeof v === "string") : [],
    );
  } catch {
    return new Set();
  }
}

export function toggled(
  paths: ReadonlySet<string>,
  path: string,
): ReadonlySet<string> {
  const next = new Set(paths);
  if (!next.delete(path)) next.add(path);
  return next;
}

/// The key of a row, and of a group's header, among the items the arrow keys
/// move through. The prefixes keep a service and a group of one name apart.
export function serviceItem(name: string): string {
  return `service:${name}`;
}

export function groupItem(path: string): string {
  return `group:${path}`;
}

/// The headers and rows on show, top to bottom.
export function visibleItems(
  groups: readonly ServiceGroup[],
  collapsed: ReadonlySet<string>,
): string[] {
  return groups.flatMap((g) => [
    groupItem(g.path),
    ...(collapsed.has(g.path)
      ? []
      : [
          ...g.services.map((s) => serviceItem(s.name)),
          ...visibleItems(g.groups, collapsed),
        ]),
  ]);
}

/// The item that stands for a service: its row, or the header of the
/// outermost collapsed group around it.
export function itemForService(
  service: ServiceSummary,
  collapsed: ReadonlySet<string>,
): string {
  const hiddenBy = enclosingPaths(service).find((path) => collapsed.has(path));
  return hiddenBy === undefined
    ? serviceItem(service.name)
    : groupItem(hiddenBy);
}
