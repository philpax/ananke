// The groups that services are shown under, built from the path each one
// names in the config (`group = "Qwen4 35B/Long context"`). The service
// list and the chat model picker share this, so both show the same groups
// in the same order.

import type { ServiceSummary } from "./client.ts";

export type ServiceGroup = {
  /// The whole path, unique among groups, or `UNGROUPED`.
  readonly path: string;
  /// The path's last name, as the operator wrote it.
  readonly name: string;
  /// The services directly in this group, in the order they were given.
  readonly services: readonly ServiceSummary[];
  readonly groups: readonly ServiceGroup[];
  /// How many services this group and the groups nested in it hold.
  readonly total: number;
  readonly running: number;
};

/// The path of the group that holds the services naming none. No configured
/// group has it, because the daemon rejects empty names.
export const UNGROUPED = "";

export function hasGroups(services: readonly ServiceSummary[]): boolean {
  return services.some((s) => groupPath(s) !== UNGROUPED);
}

/// The groups the services name, nested, with any ungrouped services last.
/// Groups sort by name: the API lists services by name rather than in
/// config order, and a name keeps its place whatever a search leaves out.
export function groupByPath(
  services: readonly ServiceSummary[],
): ServiceGroup[] {
  const members = services
    .filter((s) => groupPath(s) !== UNGROUPED)
    .map((service) => ({ service, names: groupPath(service).split("/") }));
  const loose = services.filter((s) => groupPath(s) === UNGROUPED);
  return loose.length === 0
    ? nest(members, UNGROUPED)
    : [...nest(members, UNGROUPED), toGroup(UNGROUPED, UNGROUPED, loose, [])];
}

/// Every service in the order the groups show them: a group's own services,
/// then those of the groups nested in it.
export function servicesInOrder(
  groups: readonly ServiceGroup[],
): ServiceSummary[] {
  return groups.flatMap((g) => [...g.services, ...servicesInOrder(g.groups)]);
}

/// The paths of the groups around a service, outermost first.
export function enclosingPaths(service: ServiceSummary): string[] {
  const names = groupPath(service).split("/");
  return names.map((_, i) => names.slice(0, i + 1).join("/"));
}

/// A service and the names still to descend through to reach its group.
type Member = {
  readonly service: ServiceSummary;
  readonly names: readonly string[];
};

function groupPath(service: ServiceSummary): string {
  return service.group ?? UNGROUPED;
}

function nest(members: readonly Member[], parent: string): ServiceGroup[] {
  const byName = new Map<string, Member[]>();
  for (const { service, names } of members) {
    const [name, ...rest] = names;
    if (name === undefined) continue;
    const member = { service, names: rest };
    const group = byName.get(name);
    if (group) group.push(member);
    else byName.set(name, [member]);
  }
  return [...byName.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([name, inside]) => {
      const path = parent === UNGROUPED ? name : `${parent}/${name}`;
      const direct = inside.filter((m) => m.names.length === 0);
      return toGroup(
        path,
        name,
        direct.map((m) => m.service),
        nest(inside, path),
      );
    });
}

function toGroup(
  path: string,
  name: string,
  services: readonly ServiceSummary[],
  groups: readonly ServiceGroup[],
): ServiceGroup {
  const running = services.filter((s) => s.state === "running").length;
  return {
    path,
    name,
    services,
    groups,
    total: groups.reduce((sum, g) => sum + g.total, services.length),
    running: groups.reduce((sum, g) => sum + g.running, running),
  };
}
