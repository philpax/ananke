// The form that places a reservation: an optional label and an amount for
// each device. It checks what was typed and shows a refusal by the daemon.
// The view decides where it appears and what happens after it closes.

import { useId, useRef, useState, type FormEvent } from "react";
import { useTranslation } from "react-i18next";

import { useCreateReservation } from "../../api/hooks.ts";
import { formatBytes } from "../../util.ts";
import { reservationName } from "../events/eventSummary.ts";
import { Button } from "../ui/button/Button.tsx";
import { Message } from "../ui/feedback/Message.tsx";
import { TextInput } from "../ui/form/TextInput.tsx";
import { Panel } from "../ui/layout/Panel.tsx";
import {
  EMPTY_FORM,
  formRequest,
  ignoreHeldEnter,
  type DeviceBudget,
  type FormProblem,
  type ReservationForm,
} from "./reservations.ts";

export function NewReservation({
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
  // Known at once, where `create.isPending` waits for a render that a second
  // press can beat.
  const sending = useRef(false);
  const [problem, setProblem] = useState<FormProblem | null>(null);
  const problemId = useId();
  const hasProblem = (device: string) =>
    problem !== null &&
    (problem.kind === "no_devices" || problem.device === device);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (sending.current) return;
    create.reset();
    const parsed = formRequest(form, budgets);
    if (!parsed.ok) {
      setProblem(parsed.problem);
      return;
    }
    setProblem(null);
    sending.current = true;
    // Answer straight away: the evicted services show as stopping in the
    // live list rather than holding the button for their shutdown.
    create.mutate(
      { ...parsed.request, wait: false },
      {
        onSettled: () => {
          sending.current = false;
        },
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
      <form
        onSubmit={submit}
        onKeyDown={ignoreHeldEnter}
        className="flex flex-col gap-4"
      >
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
          {/* Disabling it would drop the focus when the daemon refuses. */}
          <Button type="submit" tone="primary" aria-disabled={create.isPending}>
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
