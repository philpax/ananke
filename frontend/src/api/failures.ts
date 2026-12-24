// How the UI classifies what the daemon reports as a service's failures.

import type { FailureKind } from "./client.ts";

/// Whether a start is known to have failed. An exit that the container runtime
/// could not confirm is not one, even during a start.
export function isStartFailure(kind: FailureKind): boolean {
  switch (kind) {
    case "plan_failed":
    case "launch_failed":
    case "exited_early":
    case "health_timeout":
    case "oom":
      return true;
    case "crashed":
    case "exit_unconfirmed":
    case "auto_restart_loop":
      return false;
    default: {
      const unreachable: never = kind;
      return unreachable;
    }
  }
}
