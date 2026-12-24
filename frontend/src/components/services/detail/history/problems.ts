// What the service detail says about a service's failures, and where. Pure,
// so the wording and the ordering are testable without a render.

import type { TFunction } from "i18next";

import type {
  DisableReason,
  FailureEvent,
  ServiceDetail,
} from "../../../../api/client.ts";
import {
  failureLabelKey,
  isFaultReason,
  needsAttention,
  stateLabelKey,
} from "../../../ui/status/stateTone.ts";
import type { Tone } from "../../../ui/tone.ts";

type Failing = Pick<ServiceDetail, "state" | "disabled_reason" | "last_error">;

/// Whether the detail should lead with a problem: the service last failed and
/// has not been healthy since, or its state alone says that something is wrong.
export function hasProblem(detail: Failing): boolean {
  return detail.last_error != null || needsAttention(detail);
}

/// An operator who disabled a failing service has dealt with it, so what it
/// last failed with is only information.
export function problemTone(detail: Failing): Tone {
  return detail.state === "disabled" && !needsAttention(detail)
    ? "neutral"
    : "danger";
}

/// What happened, in a few words, and who disabled the service since: the
/// daemon because of it, or an operator.
export function problemHeading(detail: Failing, t: TFunction): string {
  const reason = detail.disabled_reason;
  if (detail.state === "disabled" && reason != null && isFaultReason(reason))
    return t(disabledHeadingKey(reason));
  if (detail.last_error != null)
    return t(
      reason === "user_disabled"
        ? "serviceDetail.disabledByOperator"
        : "serviceDetail.lastError",
      { kind: t(failureLabelKey(detail.last_error.kind)) },
    );
  return t(stateLabelKey(detail.state));
}

/// The failures before the one the detail leads with, newest first.
export function earlierFailures(
  detail: Pick<ServiceDetail, "last_error" | "recent_failures">,
): readonly FailureEvent[] {
  const failures = detail.recent_failures ?? [];
  const last = detail.last_error;
  if (last == null) return failures;
  return failures.filter(
    (f) => f.at_ms !== last.at_ms || f.run_id !== last.run_id,
  );
}

function disabledHeadingKey(reason: DisableReason): string {
  return reason === "auto_restart_loop"
    ? "serviceDetail.disabledByRestarts"
    : "serviceDetail.disabledByFailedStarts";
}
