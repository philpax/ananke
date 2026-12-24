// The composer's model picker: a button showing the model's state, vision
// support, and whether it is unlisted, that opens into a filter field over
// the chat models, under the groups the config gives them. Enter picks the
// first match shown and Escape closes.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { useTranslation } from "react-i18next";

import type { ServiceSummary } from "../../../api/client.ts";
import {
  UNGROUPED,
  groupByPath,
  hasGroups,
  servicesInOrder,
  type ServiceGroup,
} from "../../../api/serviceGroups.ts";
import { cn } from "../../ui/cn.ts";
import { fieldVariants } from "../../ui/form/fieldVariants.ts";
import { TextInput } from "../../ui/form/TextInput.tsx";
import { UnlistedMark } from "../../services/UnlistedMark.tsx";
import { Icon } from "../../ui/icon/Icon.tsx";
import { StatusDot } from "../../ui/status/StatusDot.tsx";

type ModelDropdownProps = {
  readonly models: readonly ServiceSummary[];
  readonly selected: string | null;
  readonly onSelect: (name: string) => void;
  readonly className?: string;
};

export function ModelDropdown({
  models,
  selected,
  onSelect,
  className,
}: ModelDropdownProps) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState("");
  const ref = useRef<HTMLDivElement>(null);

  const close = () => {
    setOpen(false);
    setFilter("");
  };
  const pick = (name: string) => {
    onSelect(name);
    close();
  };

  useEffect(() => {
    if (!open) return;
    const handler = (e: Event) => {
      if (e.target instanceof Node && !ref.current?.contains(e.target)) {
        setOpen(false);
        setFilter("");
      }
    };
    document.addEventListener("mousedown", handler);
    document.addEventListener("touchstart", handler);
    return () => {
      document.removeEventListener("mousedown", handler);
      document.removeEventListener("touchstart", handler);
    };
  }, [open]);

  const current = models.find((s) => s.name === selected);
  const needle = filter.toLowerCase();
  const shown = needle
    ? models.filter((s) => s.name.toLowerCase().includes(needle))
    : models;
  const grouped = hasGroups(models);
  const groups = groupByPath(shown);
  const first = servicesInOrder(groups)[0];

  const renderOption = (s: ServiceSummary) => (
    <button
      key={s.name}
      type="button"
      onClick={() => pick(s.name)}
      className={cn(
        "flex w-full items-center gap-2 px-3 py-1.5 text-left text-sm hover:bg-hover",
        s.name === selected && "bg-selected",
      )}
    >
      <ModelLabel service={s} wrap={grouped} />
    </button>
  );

  return (
    <div ref={ref} className={cn("relative", className)}>
      {open ? (
        <TextInput
          autoFocus
          value={filter}
          aria-label={t("chat.filterModels")}
          placeholder={t("chat.filterModels")}
          onChange={(e) => setFilter(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") close();
            else if (e.key === "Enter" && first) pick(first.name);
          }}
          className="w-full"
        />
      ) : (
        <button
          type="button"
          aria-haspopup="listbox"
          onClick={() => setOpen(true)}
          className={cn(
            fieldVariants({ size: "md" }),
            "flex w-full items-center gap-2 text-left hover:border-line-hover",
          )}
        >
          {current ? (
            <ModelLabel service={current} />
          ) : (
            <span className="truncate text-faint">
              {selected ?? t("chat.selectModelPlaceholder")}
            </span>
          )}
          <Icon name="chevron" size="3.5" className="ml-auto text-muted" />
        </button>
      )}
      {open && (
        <div className="absolute bottom-full left-0 z-20 mb-1 max-h-72 w-full overflow-y-auto border border-line-strong bg-surface">
          {shown.length === 0 ? (
            <p className="px-3 py-2 text-sm text-muted">
              {t("chat.noMatchingModels")}
            </p>
          ) : grouped ? (
            groups.map((g) => (
              <ModelGroup key={g.path} group={g} renderOption={renderOption} />
            ))
          ) : (
            shown.map(renderOption)
          )}
        </div>
      )}
    </div>
  );
}

function ModelGroup({
  group,
  renderOption,
}: {
  readonly group: ServiceGroup;
  readonly renderOption: (service: ServiceSummary) => ReactNode;
}) {
  const { t } = useTranslation();
  const ungrouped = group.path === UNGROUPED;
  const path = ungrouped ? t("services.ungrouped") : group.path;
  return (
    <div role="group" aria-label={path}>
      <p className="px-3 pt-2 pb-1 text-xs font-semibold wrap-anywhere text-muted">
        {ungrouped ? path : group.name}
      </p>
      {group.services.map(renderOption)}
      {group.groups.length > 0 && (
        <div className="ml-3 border-l border-line-strong">
          {group.groups.map((g) => (
            <ModelGroup key={g.path} group={g} renderOption={renderOption} />
          ))}
        </div>
      )}
    </div>
  );
}

function ModelLabel({
  service,
  wrap = false,
}: {
  readonly service: ServiceSummary;
  /// Show the whole name over several lines rather than cutting it off.
  readonly wrap?: boolean;
}) {
  return (
    <>
      <StatusDot state={service.state} reason={service.disabled_reason} />
      <span
        className={cn(
          "min-w-0 font-mono text-ink",
          wrap ? "wrap-anywhere" : "truncate",
        )}
      >
        {service.name}
      </span>
      {service.has_mmproj && (
        <span className="inline-flex shrink-0 items-center" title="vision">
          <Icon name="eye" size="3.5" className="text-vision" />
          <span className="sr-only">vision</span>
        </span>
      )}
      <UnlistedMark service={service} />
    </>
  );
}
