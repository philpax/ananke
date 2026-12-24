// A configured group in the service list: a header that collapses it, its own
// services, then the groups nested in it. A collapsed group's header counts the
// services in it that need attention, because their rows are out of sight.

import type { ReactNode, Ref } from "react";
import { useTranslation } from "react-i18next";

import type { ServiceSummary } from "../../../api/client.ts";
import {
  UNGROUPED,
  servicesInOrder,
  type ServiceGroup,
} from "../../../api/serviceGroups.ts";
import { cn } from "../../ui/cn.ts";
import { Icon } from "../../ui/icon/Icon.tsx";
import { StatusDot } from "../../ui/status/StatusDot.tsx";
import { needsAttention } from "../../ui/status/stateTone.ts";
import { groupItem } from "./listGrouping.ts";

type ListGroupProps = {
  readonly group: ServiceGroup;
  readonly nested?: boolean;
  readonly collapsed: ReadonlySet<string>;
  readonly onToggle: (path: string) => void;
  /// The item holding the list's single tab stop.
  readonly current: string | undefined;
  /// The item standing for the selected service: this group's header when the
  /// group is collapsed around it.
  readonly selectedItem: string | undefined;
  readonly selectedRef: Ref<HTMLButtonElement>;
  readonly renderRow: (service: ServiceSummary) => ReactNode;
};

export function ListGroup({
  group,
  nested = false,
  ...shared
}: ListGroupProps) {
  const { t } = useTranslation();
  const { collapsed, onToggle, current, selectedItem, selectedRef, renderRow } =
    shared;
  const item = groupItem(group.path);
  const open = !collapsed.has(group.path);
  const ungrouped = group.path === UNGROUPED;
  const path = ungrouped ? t("services.ungrouped") : group.path;
  const attention = open
    ? 0
    : servicesInOrder([group]).filter(needsAttention).length;
  return (
    <div>
      <button
        ref={item === selectedItem ? selectedRef : undefined}
        type="button"
        data-list-item={item}
        tabIndex={item === current ? 0 : -1}
        aria-expanded={open}
        aria-current={item === selectedItem ? "true" : undefined}
        title={path}
        onClick={() => onToggle(group.path)}
        className={cn(
          "flex w-full items-start gap-1.5 border-y border-l-4 border-y-line bg-detail px-2 py-1.5 text-left text-sm -outline-offset-2 hover:bg-hover",
          // Only the outermost header sticks, so deep nesting cannot fill
          // the list with headers. Either is positioned, to contain the text
          // for screen readers, which would otherwise stretch the list.
          nested ? "relative" : "sticky top-0 z-10",
          item === selectedItem ? "border-l-accent" : "border-l-transparent",
        )}
      >
        <Icon
          name="chevron"
          size="3.5"
          className={cn("mt-0.5 text-muted", !open && "-rotate-90")}
        />
        <span
          className={cn(
            "min-w-0 flex-1 font-semibold text-body",
            // A sticky header stays one line high, so it fits the list's
            // scroll padding and cannot cover the focused row.
            nested ? "wrap-anywhere" : "truncate",
          )}
        >
          {ungrouped ? path : group.name}
        </span>
        {attention > 0 && (
          <span
            className="flex shrink-0 items-center gap-1 text-xs text-danger tabular-nums"
            title={t("nav.attentionServices", { count: attention })}
          >
            <StatusDot tone="danger" />
            <span aria-hidden="true">{attention}</span>
            <span className="sr-only">
              {t("nav.attentionServices", { count: attention })}
            </span>
          </span>
        )}
        <span className="shrink-0 text-xs text-muted tabular-nums">
          {t("services.list.groupRunning", {
            running: group.running,
            total: group.total,
          })}
        </span>
      </button>
      {open && group.services.length > 0 && (
        <ul aria-label={path}>{group.services.map(renderRow)}</ul>
      )}
      {open && group.groups.length > 0 && (
        <div className="ml-3 border-l border-line-strong">
          {group.groups.map((g) => (
            <ListGroup key={g.path} group={g} nested {...shared} />
          ))}
        </div>
      )}
    </div>
  );
}
