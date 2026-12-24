// Reservations (`/reservations`): how each device's memory splits between
// manual reservations and service pledges, the manual reservations an
// operator placed, and the services holding memory. A manual reservation
// outranks every service, so placing one stops whatever is in the way; a
// service's row offers a stop as a shortcut, while its page stays the place
// to manage it.

import { Fragment, useLayoutEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import {
  useDeviceName,
  useDevices,
  useLifecycle,
  useRemoveReservation,
  useReservations,
} from "../../api/hooks.ts";
import type {
  ManualReservation,
  ServiceReservation,
} from "../../api/client.ts";
import { formatBytes, formatTimestamp } from "../../util.ts";
import { reservationName } from "../events/eventSummary.ts";
import { Button } from "../ui/button/Button.tsx";
import { MemoryBar, MemorySwatch } from "../ui/data/MemoryBar.tsx";
import { DeviceLabel } from "../ui/device/DeviceLabel.tsx";
import { EmptyState } from "../ui/feedback/EmptyState.tsx";
import { Message } from "../ui/feedback/Message.tsx";
import { PageHeader } from "../ui/layout/PageHeader.tsx";
import { Panel } from "../ui/layout/Panel.tsx";
import { stateLabelKey, stateTone } from "../ui/status/stateTone.ts";
import { toneText } from "../ui/tone.ts";
import { NewReservation } from "./NewReservation.tsx";
import {
  deviceBudgets,
  deviceEntries,
  ignoreHeldEnter,
  nearestRow,
  type DeviceBudget,
} from "./reservations.ts";

export function ReservationsView() {
  const { t } = useTranslation();
  const reservations = useReservations();
  const devices = useDevices();
  const [formOpen, setFormOpen] = useState(false);
  // The button is away while the form is open, and takes the focus back when
  // it returns, though not when the page first renders.
  const [formWasOpen, setFormWasOpen] = useState(false);
  const [placed, setPlaced] = useState<{
    readonly id: number;
    readonly text: string;
  } | null>(null);
  const budgets = deviceBudgets(devices.data ?? []);
  const manual = reservations.data?.manual ?? [];
  const services = reservations.data?.services ?? [];

  return (
    <div className="flex h-full min-h-0 flex-col">
      <PageHeader
        title={t("reservations.title")}
        meta={`${t("reservations.metaManual", { count: manual.length })} · ${t(
          "reservations.metaServices",
          { count: services.length },
        )}`}
        actions={
          !formOpen && (
            <Button
              tone="primary"
              icon="plus"
              autoFocus={formWasOpen}
              onKeyDown={ignoreHeldEnter}
              onClick={() => {
                setPlaced(null);
                setFormOpen(true);
                setFormWasOpen(true);
              }}
            >
              {t("reservations.new")}
            </Button>
          )
        }
      />
      {/* Positioned, so that the hidden device names scroll with their rows
          instead of stretching the page. */}
      <div className="relative min-h-0 flex-1 overflow-auto bg-canvas">
        <div className="flex flex-col gap-4 p-4">
          {reservations.error && (
            <Message kind="error" text={reservations.error.message} />
          )}
          {devices.error && (
            <Message kind="error" text={devices.error.message} />
          )}
          <Panel heading={t("reservations.devices")}>
            {budgets.length === 0 ? (
              <Message kind="loading" />
            ) : (
              <ul className="flex flex-col gap-3">
                {budgets.map((b) => (
                  <DeviceRow key={b.id} budget={b} />
                ))}
              </ul>
            )}
          </Panel>
          {formOpen && (
            <NewReservation
              budgets={budgets}
              onClose={() => setFormOpen(false)}
              onPlaced={(id, text) => {
                setPlaced({ id, text });
                setFormOpen(false);
              }}
            />
          )}
          {placed && manual.some((r) => r.id === placed.id) && (
            <p role="status" className="text-sm text-ok">
              {placed.text}
            </p>
          )}
          <Panel heading={t("reservations.manual")} padding="none">
            {reservations.isPending ? (
              <Message kind="loading" className="px-4" />
            ) : (
              <ManualList manual={manual} />
            )}
          </Panel>
          <Panel heading={t("reservations.services")} padding="none">
            {reservations.isPending ? (
              <Message kind="loading" className="px-4" />
            ) : services.length === 0 ? (
              <EmptyState message={t("reservations.noServices")} />
            ) : (
              <ul className="divide-y divide-line-subtle">
                {services.map((r) => (
                  <ServiceRow key={r.service} reservation={r} />
                ))}
              </ul>
            )}
          </Panel>
        </div>
      </div>
    </div>
  );
}

function DeviceRow({ budget }: { readonly budget: DeviceBudget }) {
  const { t } = useTranslation();
  // In the order the bar draws them.
  const held = [
    {
      kind: "others",
      bytes: budget.services,
      text: t("reservations.servicesBytes", {
        bytes: formatBytes(budget.services),
      }),
    },
    {
      kind: "self",
      bytes: budget.manual,
      text: t("reservations.reserved", { bytes: formatBytes(budget.manual) }),
    },
  ] as const;
  const shown = held.filter((part) => part.bytes > 0);
  const unreserved = t("reservations.unreservedOf", {
    bytes: formatBytes(budget.unpledged),
    total: formatBytes(budget.total),
  });
  const summary = [...shown.map((part) => part.text), unreserved].join(" · ");
  return (
    <li className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-mono text-sm font-semibold text-ink">
          {budget.id}
        </span>
        <span className="text-xs text-muted">{budget.name}</span>
      </div>
      <MemoryBar
        variant="placement"
        total={budget.total}
        others={budget.services}
        self={budget.manual}
        size="md"
        label={`${budget.id}: ${summary}`}
      />
      <span className="text-xs text-muted">
        {shown.map((part) => (
          <Fragment key={part.kind}>
            <span className="inline-flex items-center gap-1.5">
              <MemorySwatch kind={part.kind} />
              {part.text}
            </span>
            {" · "}
          </Fragment>
        ))}
        {unreserved}
      </span>
    </li>
  );
}

function DeviceAmounts({
  devices,
}: {
  readonly devices: Readonly<Record<string, number>>;
}) {
  const deviceName = useDeviceName();
  return (
    <span className="flex flex-wrap items-center gap-x-4 font-mono text-xs text-soft">
      {deviceEntries(devices).map(([device, bytes]) => (
        <span
          key={device}
          className="inline-flex shrink-0 items-center gap-1.5"
        >
          <DeviceLabel device={{ id: device, name: deviceName(device) }} />
          <span className="min-w-[9ch] text-right">{formatBytes(bytes)}</span>
        </span>
      ))}
    </span>
  );
}

function ManualList({
  manual,
}: {
  readonly manual: readonly ManualReservation[];
}) {
  const { t } = useTranslation();
  const listRef = useRef<HTMLDivElement>(null);
  const focusedRow = useRef<number | null>(null);
  const shownRows = useRef<readonly number[]>([]);

  // A row takes the focus with it when it goes away, whoever removed it.
  // React fires no blur for that, so `focusedRow` still names the row.
  useLayoutEffect(() => {
    const before = shownRows.current;
    const after = manual.map((r) => r.id);
    shownRows.current = after;
    const gone = focusedRow.current;
    if (gone === null || after.includes(gone)) return;
    const next = nearestRow(before, after, gone);
    // `onFocus` waits until the window is in the foreground.
    focusedRow.current = next ?? null;
    if (next === undefined) listRef.current?.focus();
    else
      listRef.current?.querySelectorAll("button")[after.indexOf(next)]?.focus();
  }, [manual]);

  return (
    <div
      ref={listRef}
      role="group"
      aria-label={t("reservations.manual")}
      tabIndex={-1}
    >
      {manual.length === 0 ? (
        <EmptyState icon="lock" message={t("reservations.noManual")} />
      ) : (
        <ul className="divide-y divide-line-subtle">
          {manual.map((r) => (
            <ManualRow
              key={r.id}
              reservation={r}
              onFocus={() => (focusedRow.current = r.id)}
              onBlur={() => (focusedRow.current = null)}
            />
          ))}
        </ul>
      )}
    </div>
  );
}

function ManualRow({
  reservation,
  onFocus,
  onBlur,
}: {
  readonly reservation: ManualReservation;
  readonly onFocus: () => void;
  readonly onBlur: () => void;
}) {
  const { t } = useTranslation();
  const remove = useRemoveReservation();
  const name = reservationName(reservation.id, reservation.label, t);
  const placedAt = formatTimestamp(reservation.created_at_ms);
  return (
    <li className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
      <div className="flex w-full min-w-0 flex-col gap-1 md:w-1/3">
        <span className="text-sm font-semibold wrap-anywhere text-ink">
          {name}
        </span>
        <span className="text-xs text-muted">
          {reservation.label
            ? t("reservations.manualMeta", {
                id: reservation.id,
                time: placedAt,
              })
            : placedAt}
        </span>
      </div>
      <DeviceAmounts devices={reservation.devices} />
      <div className="ml-auto flex items-center gap-2">
        {remove.error && <Message kind="error" text={remove.error.message} />}
        <Button
          tone="stop"
          size="sm"
          icon="trash"
          // Disabling it would drop the focus, which has to stay here if the
          // removal fails.
          aria-disabled={remove.isPending}
          onClick={(e) => {
            // The next row slides under the pointer, where the second click
            // of a double-click would remove it as well.
            if (e.detail > 1 || remove.isPending) return;
            remove.mutate(reservation.id);
          }}
          onKeyDown={ignoreHeldEnter}
          onFocus={onFocus}
          onBlur={(e) => {
            // The window going to the background fires this too, but leaves
            // the button active.
            if (document.activeElement !== e.currentTarget) onBlur();
          }}
          aria-label={t("reservations.removeNamed", { name })}
        >
          {t("reservations.remove")}
        </Button>
      </div>
    </li>
  );
}

function ServiceRow({
  reservation,
}: {
  readonly reservation: ServiceReservation;
}) {
  const { t } = useTranslation();
  const lifecycle = useLifecycle();
  const stoppable =
    reservation.state === "running" || reservation.state === "starting";
  return (
    <li className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
      <div className="flex w-full min-w-0 flex-col gap-1 md:w-1/3">
        <Link
          to={`/services/${encodeURIComponent(reservation.service)}`}
          className="font-mono text-sm font-semibold wrap-anywhere text-ink hover:text-accent hover:underline"
        >
          {reservation.service}
        </Link>
        <span className="flex flex-wrap items-center gap-2 text-xs text-muted">
          <span className={toneText({ tone: stateTone(reservation.state) })}>
            {t(stateLabelKey(reservation.state))}
          </span>
          {reservation.inflight_count > 0 &&
            t("reservations.inflight", { count: reservation.inflight_count })}
        </span>
      </div>
      <DeviceAmounts devices={reservation.devices} />
      <div className="ml-auto flex items-center gap-2">
        {lifecycle.error && (
          <Message kind="error" text={lifecycle.error.message} />
        )}
        {stoppable && (
          <Button
            tone="quiet"
            size="sm"
            icon="stop"
            disabled={lifecycle.isPending}
            onClick={() =>
              lifecycle.mutate({ action: "stop", name: reservation.service })
            }
            aria-label={t("reservations.stopNamed", {
              name: reservation.service,
            })}
          >
            {t("reservations.stop")}
          </Button>
        )}
      </div>
    </li>
  );
}
