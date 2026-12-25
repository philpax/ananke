// The service list: search, sort, and a favourites filter over services
// grouped by the config's groups or by state. The rows and the headers of
// configured groups share one tab stop; the arrow keys, Home, and End move
// it, and Tab from a row reaches that row's own controls.

import {
  useEffect,
  useRef,
  useState,
  type FocusEvent,
  type KeyboardEvent,
} from "react";
import { useTranslation } from "react-i18next";
import { useLocation } from "react-router-dom";

import type { ServiceSummary } from "../../../api/client.ts";
import { toggleFavourite, useFavourites } from "../../../api/favourites.ts";
import { useServices } from "../../../api/hooks.ts";
import { groupByPath, hasGroups } from "../../../api/serviceGroups.ts";
import { useStoredValue } from "../../../hooks/useStoredValue.ts";
import { Message } from "../../ui/feedback/Message.tsx";
import { Checkbox } from "../../ui/form/Checkbox.tsx";
import { SegmentedToggle } from "../../ui/form/SegmentedToggle.tsx";
import { TextInput } from "../../ui/form/TextInput.tsx";
import { rangeSearch } from "../../ui/form/timeRange.ts";
import { GroupHeader } from "../../ui/layout/GroupHeader.tsx";
import { stateLabelKey, stateTone } from "../../ui/status/stateTone.ts";
import { ListGroup } from "./ListGroup.tsx";
import { ServiceListRow } from "./ServiceListRow.tsx";
import {
  GROUPINGS,
  itemForService,
  parseCollapsed,
  resolveGrouping,
  serviceItem,
  toggled,
  visibleItems,
} from "./listGrouping.ts";
import {
  SORT_ORDERS,
  filterServices,
  groupByState,
  parseSortOrder,
  sortServices,
} from "./serviceList.ts";
import { useServiceSparklines } from "./useServiceSparklines.ts";

export function ServiceList({
  selected,
}: {
  readonly selected: string | undefined;
}) {
  const { t } = useTranslation();
  const { search } = useLocation();
  const services = useServices();
  const favourites = useFavourites();
  const spark = useServiceSparklines();
  const [query, setQuery] = useState("");
  const [favouritesOnly, setFavouritesOnly] = useState(false);
  const [order, setOrder] = useStoredValue(SORT_KEY, parseSortOrder);
  const [stored, setGrouping] = useStoredValue(GROUPING_KEY, (raw) => raw);
  const [keptCollapsed, setKeptCollapsed] = useStoredValue(
    COLLAPSED_KEY,
    parseCollapsed,
  );
  // A search opens every group, so that no match is hidden. Groups collapsed
  // during it stay that way only until the query changes.
  const [searchCollapsed, setSearchCollapsed] =
    useState<ReadonlySet<string>>(NONE);
  const [focused, setFocused] = useState<string | undefined>(undefined);

  const all = services.data ?? [];
  const grouping = resolveGrouping(stored, all);
  const searching = query.trim() !== "";
  const collapsed = searching ? searchCollapsed : keptCollapsed;
  const shown = sortServices(
    filterServices(all, { query, favouritesOnly, favourites }),
    order,
    favourites,
  );
  const groups = groupByPath(shown);
  const stateGroups = groupByState(shown);
  const items =
    grouping === "group"
      ? visibleItems(groups, collapsed)
      : stateGroups.flatMap((g) => g.services.map((s) => serviceItem(s.name)));
  const selectedService = shown.find((s) => s.name === selected);
  const selectedItem =
    selectedService &&
    itemForService(selectedService, grouping === "group" ? collapsed : NONE);
  const current =
    [focused, selectedItem].find((i) => i !== undefined && items.includes(i)) ??
    items[0];
  const range = rangeSearch(search);

  function onToggle(path: string) {
    const next = toggled(collapsed, path);
    if (searching) setSearchCollapsed(next);
    else setKeptCollapsed(JSON.stringify([...next]));
  }

  // A deep link lands on a service that may be far down the list, and that
  // is not in the list until the services load. The element is the service's
  // link, or the header of the collapsed group around it. A link is only the
  // first line of its row, which has to be in view as a whole.
  const selectedElement = useRef<HTMLElement>(null);
  const selectedRef = (element: HTMLElement | null) => {
    selectedElement.current = element;
  };
  const loaded = services.data !== undefined;
  useEffect(() => {
    const element = selectedElement.current;
    const row = element?.closest("li") ?? element;
    row?.scrollIntoView?.({ block: "nearest" });
  }, [selected, loaded]);

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    const elements = [
      ...e.currentTarget.querySelectorAll<HTMLElement>("[data-list-item]"),
    ];
    const index = elements.findIndex((el) => el === e.target);
    if (index === -1) return;
    const target =
      e.key === "ArrowDown"
        ? elements[Math.min(index + 1, elements.length - 1)]
        : e.key === "ArrowUp"
          ? elements[Math.max(index - 1, 0)]
          : e.key === "Home"
            ? elements[0]
            : e.key === "End"
              ? elements.at(-1)
              : undefined;
    if (target === undefined) return;
    e.preventDefault();
    target.focus();
  }

  // However an item came to be focused, it takes the tab stop. A focused
  // control inside a row is not an item and leaves the stop where it is.
  function onFocus(e: FocusEvent<HTMLDivElement>) {
    const item = e.target.dataset.listItem;
    if (item !== undefined) setFocused(item);
  }

  const renderRow = (s: ServiceSummary) => (
    <ServiceListRow
      key={s.name}
      service={s}
      href={`/services/${encodeURIComponent(s.name)}${range}`}
      selected={s.name === selected}
      current={serviceItem(s.name) === current}
      showState={grouping === "group"}
      favourite={favourites.has(s.name)}
      onFavourite={() => toggleFavourite(s.name)}
      spark={spark.byService.get(s.name)}
      xMin={spark.xMin}
      xMax={spark.xMax}
      linkRef={s.name === selected ? selectedRef : undefined}
    />
  );

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-col gap-2 border-b border-line px-3 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <SegmentedToggle
            label={t("services.list.sort")}
            options={SORT_ORDERS.map((o) => ({
              label: t(`services.list.sortOrders.${o}`),
              value: o,
            }))}
            selected={order}
            onChange={setOrder}
          />
          <Checkbox
            label={t("services.list.favouritesOnly")}
            checked={favouritesOnly}
            onChange={setFavouritesOnly}
            className="text-xs"
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <TextInput
            type="search"
            size="sm"
            aria-label={t("services.list.search")}
            placeholder={t("services.list.searchPlaceholder")}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSearchCollapsed(NONE);
            }}
            className="min-w-24 flex-1"
          />
          {hasGroups(all) && (
            <SegmentedToggle
              label={t("services.list.grouping")}
              options={GROUPINGS.map((g) => ({
                label: t(`services.list.groupings.${g}`),
                value: g,
              }))}
              selected={grouping}
              onChange={setGrouping}
            />
          )}
        </div>
      </div>
      <div
        onKeyDown={onKeyDown}
        onFocus={onFocus}
        // The scroll padding keeps a row that the arrow keys reach clear of
        // the sticky header above it.
        className="min-h-0 flex-1 scroll-pt-10 overflow-y-auto"
      >
        {services.isPending && <Message kind="loading" className="px-3" />}
        {services.error && (
          <Message
            kind="error"
            text={services.error.message}
            className="px-3"
          />
        )}
        {services.data && shown.length === 0 && (
          <Message
            kind="empty"
            text={t("services.list.noMatch")}
            className="px-3"
          />
        )}
        {grouping === "group" &&
          groups.map((group) => (
            <ListGroup
              key={group.path}
              group={group}
              collapsed={collapsed}
              onToggle={onToggle}
              current={current}
              selectedItem={selectedItem}
              selectedRef={selectedRef}
              renderRow={renderRow}
            />
          ))}
        {grouping === "state" &&
          stateGroups.map((group) => {
            const label = t(stateLabelKey(group.state));
            return (
              <div key={group.state}>
                <GroupHeader
                  tone={stateTone(group.state)}
                  count={group.services.length}
                >
                  {label}
                </GroupHeader>
                <ul aria-label={label}>{group.services.map(renderRow)}</ul>
              </div>
            );
          })}
      </div>
    </div>
  );
}

const SORT_KEY = "ananke-sort-order";
const GROUPING_KEY = "ananke-list-grouping";
const COLLAPSED_KEY = "ananke-collapsed-groups";
const NONE: ReadonlySet<string> = new Set();
