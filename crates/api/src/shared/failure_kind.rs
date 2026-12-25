//! What went wrong when a service failed.

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// What went wrong when a service failed to start or stopped working.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    /// The start could not be planned, so nothing was launched: the model file
    /// could not be read or estimated, or the config does not suit the devices.
    PlanFailed,
    /// The process or container could not be launched, or another service is on
    /// its private port.
    LaunchFailed,
    /// The process exited before its health check passed.
    ExitedEarly,
    /// The health check did not pass within its timeout.
    HealthTimeout,
    /// The process was OOM-killed shortly after spawning.
    Oom,
    /// The process exited after the service was running.
    Crashed,
    /// The container runtime stopped answering, so it is not known whether the
    /// container has ended.
    ExitUnconfirmed,
    /// Auto-restart tripped its flap cap.
    AutoRestartLoop,
}

impl FailureKind {
    /// Every kind.
    pub const ALL: [Self; 8] = [
        Self::PlanFailed,
        Self::LaunchFailed,
        Self::ExitedEarly,
        Self::HealthTimeout,
        Self::Oom,
        Self::Crashed,
        Self::ExitUnconfirmed,
        Self::AutoRestartLoop,
    ];

    /// The kind's wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PlanFailed => "plan_failed",
            Self::LaunchFailed => "launch_failed",
            Self::ExitedEarly => "exited_early",
            Self::HealthTimeout => "health_timeout",
            Self::Oom => "oom",
            Self::Crashed => "crashed",
            Self::ExitUnconfirmed => "exit_unconfirmed",
            Self::AutoRestartLoop => "auto_restart_loop",
        }
    }

    /// The kind with this wire name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.as_str() == name)
    }

    /// Whether a start is known to have failed, which counts towards the cap
    /// that disables a service. An exit that nobody confirmed does not, even
    /// during a start: the runtime failed, not the service. The supervisor also
    /// leaves out a start that another service kept off its port.
    pub fn is_start_failure(self) -> bool {
        match self {
            Self::PlanFailed
            | Self::LaunchFailed
            | Self::ExitedEarly
            | Self::HealthTimeout
            | Self::Oom => true,
            Self::Crashed | Self::ExitUnconfirmed | Self::AutoRestartLoop => false,
        }
    }
}

impl std::fmt::Display for FailureKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names are stored as well as sent, so the two must not drift.
    #[test]
    fn names_match_the_wire_and_read_back() {
        for kind in FailureKind::ALL {
            let wire = serde_json::to_value(kind).unwrap();
            assert_eq!(wire, kind.as_str());
            assert_eq!(FailureKind::from_name(kind.as_str()), Some(kind));
        }
        assert_eq!(FailureKind::from_name("other"), None);
    }
}
