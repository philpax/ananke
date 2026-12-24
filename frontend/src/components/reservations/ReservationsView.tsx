// Reservations (`/reservations`): how each device's memory splits between
// manual reservations and service pledges, the manual reservations an
// operator placed, and the services holding memory. A manual reservation
// outranks every service, so placing one stops whatever is in the way; a
// service's row offers a stop as a shortcut, while its page stays the place
// to manage it.

import { useId, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router-dom";

import {
  useCreateReservation,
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
import { MemoryBar } from "../ui/data/MemoryBar.tsx";
import { DeviceLabel } from "../ui/device/DeviceLabel.tsx";
import { EmptyState } from "../ui/feedback/EmptyState.tsx";
import { Message } from "../ui/feedback/Message.tsx";
import { TextInput } from "../ui/form/TextInput.tsx";
import { PageHeader } from "../ui/layout/PageHeader.tsx";
import { Panel } from "../ui/layout/Panel.tsx";
import { stateLabelKey, stateTone } from "../ui/status/stateTone.ts";
import { toneText } from "../ui/tone.ts";
import {
  EMPTY_FORM,
  deviceBudgets,
  deviceEntries,
  formRequest,
  type DeviceBudget,
  type FormProblem,
  type ReservationForm,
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
  const manualRef = useRef<HTMLDivElement>(null);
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
      <div className="min-h-0 flex-1 overflow-auto bg-canvas">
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
            <div
              ref={manualRef}
              role="group"
              aria-label={t("reservations.manual")}
              tabIndex={-1}
            >
              {reservations.isPending ? (
                <Message kind="loading" className="px-4" />
              ) : manual.length === 0 ? (
                <EmptyState icon="lock" message={t("reservations.noManual")} />
              ) : (
                <ul className="divide-y divide-line-subtle">
                  {manual.map((r) => (
                    <ManualRow
                      key={r.id}
                      reservation={r}
                      // The row goes away with its button, so the focus moves
                      // to what stays.
                      onRemove={() =>
                        manualRef.current?.focus({ preventScroll: true })
                      }
                    />
                  ))}
                </ul>
              )}
            </div>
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
  const summary = [
    budget.manual > 0 &&
      t("reservations.reserved", { bytes: formatBytes(budget.manual) }),
    budget.services > 0 &&
      t("reservations.servicesBytes", { bytes: formatBytes(budget.services) }),
    t("reservations.unreservedOf", {
      bytes: formatBytes(budget.unpledged),
      total: formatBytes(budget.total),
    }),
  ]
    .filter(Boolean)
    .join(" · ");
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
      <span className="text-xs text-muted">{summary}</span>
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

function ManualRow({
  reservation,
  onRemove,
}: {
  readonly reservation: ManualReservation;
  readonly onRemove: () => void;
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
          disabled={remove.isPending}
          onClick={() => {
            remove.mutate(reservation.id);
            onRemove();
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

function NewReservation({
  budgets,
  onClose,
  onPlaced,
}: {
  readonly budgets: readonly DeviceBudget[];
  readonly onClose: () => void;
  readonly onPlaced: (id: number, text: string) => void;
}) {
  const { t } = useTranslation();
  const create = useCreateReservation();
  const [form, setForm] = useState<ReservationForm>(EMPTY_FORM);
  const [problem, setProblem] = useState<FormProblem | null>(null);
  const problemId = useId();
  const hasProblem = (device: string) =>
    problem !== null &&
    (problem.kind === "no_devices" || problem.device === device);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const parsed = formRequest(form, budgets);
    if (!parsed.ok) {
      setProblem(parsed.problem);
      return;
    }
    setProblem(null);
    // Answer straight away: the evicted services show as stopping in the
    // live list rather than holding the button for their shutdown.
    create.mutate(
      { ...parsed.request, wait: false },
      {
        onSuccess: ({ reservation, evicted }) => {
          const name = reservationName(reservation.id, reservation.label, t);
          onPlaced(
            reservation.id,
            evicted.length === 0
              ? t("reservations.placed", { name })
              : t("reservations.placedEvicting", {
                  name,
                  services: evicted.join(", "),
                }),
          );
        },
      },
    );
  };

  return (
    <Panel heading={t("reservations.newTitle")}>
      <form onSubmit={submit} className="flex flex-col gap-4">
        <label className="flex min-w-0 flex-col gap-1 text-sm text-body">
          {t("reservations.label")}
          <TextInput
            autoFocus
            // Leaves room for the panel's heading when the form opens above
            // what is in view.
            className="scroll-mt-24"
            value={form.label}
            maxLength={200}
            placeholder={t("reservations.labelPlaceholder")}
            onChange={(e) => setForm({ ...form, label: e.target.value })}
          />
        </label>
        <fieldset className="flex flex-col gap-2">
          <legend className="mb-1 text-sm text-body">
            {t("reservations.amounts")}
          </legend>
          {budgets.map((b) => (
            <label
              key={b.id}
              className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm"
            >
              <span className="w-16 font-mono text-ink">{b.id}</span>
              <TextInput
                className="w-28"
                value={form.amounts[b.id] ?? ""}
                inputMode="decimal"
                mono
                placeholder="GiB"
                aria-label={t("reservations.amountFor", { device: b.id })}
                aria-invalid={hasProblem(b.id)}
                aria-describedby={hasProblem(b.id) ? problemId : undefined}
                onChange={(e) =>
                  setForm({
                    ...form,
                    amounts: { ...form.amounts, [b.id]: e.target.value },
                  })
                }
              />
              <span className="text-xs text-muted">
                {t("reservations.amountHint", {
                  bytes: formatBytes(b.unpledged),
                })}
              </span>
            </label>
          ))}
        </fieldset>
        <p className="text-xs text-muted">{t("reservations.evictionNote")}</p>
        {problem && (
          <div id={problemId}>
            <Message
              kind="error"
              text={t(`reservations.problem.${problem.kind}`, problem)}
            />
          </div>
        )}
        {create.error && <Message kind="error" text={create.error.message} />}
        <div className="flex flex-wrap items-center gap-2">
          <Button type="submit" tone="primary" disabled={create.isPending}>
            {create.isPending
              ? t("reservations.placing")
              : t("reservations.place")}
          </Button>
          <Button tone="quiet" onClick={onClose} disabled={create.isPending}>
            {t("common.cancel")}
          </Button>
        </div>
      </form>
    </Panel>
  );
}
