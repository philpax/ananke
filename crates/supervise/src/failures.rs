//! What [`RunLoop`] does when its service fails: decide whether to try again,
//! and tell the operator why.
//!
//! Each failure is written to the database, to the end of the run's own log,
//! and, for a failed start, to the event stream. The requester hears about it
//! as well, but there may not be one, and it may have given up.

use std::time::Duration;

use ananke_api::{events::Event, shared::FailureKind};
use ananke_config::manager::PortInUse;
use ananke_db::{
    logs::{LogLine, Stream},
    models::ServiceFailure,
};
use tokio::time::Instant;
use tracing::{debug, warn};

use crate::{
    RunLoop,
    handle::{EnsureSource, StartFailure, StartFailureKind},
    launch::allocate_run_id,
    state::{DisableReason, ServiceState},
    workload::WorkloadExit,
};

/// How long the background watcher waits after a failed start before it tries
/// again, by how many starts have failed within the flap window. A request or
/// an operator's start does not wait.
///
/// The watcher asks every few seconds. Without a wait, a persistent service
/// that cannot start would use up its attempts within the first minute of a
/// problem that would have passed, such as a disk that is not mounted yet.
const BACKGROUND_RETRY_WAITS: [Duration; 2] = [Duration::from_secs(30), Duration::from_secs(300)];

/// The same after a start that was refused its private port, however often.
const PORT_RETRY_WAIT: Duration = Duration::from_secs(30);

/// How long to wait for the output of a run that has ended. Its pipes close
/// with it, unless a process it left behind still holds them.
const OUTPUT_SETTLE_TIMEOUT: Duration = Duration::from_secs(1);

/// How long to wait for the daemon to notice a shutdown that a process seems to
/// have died of. Both are signalled at the same moment, so either can be first.
const SHUTDOWN_NOTICE_TIMEOUT: Duration = Duration::from_millis(250);

/// The most of a last output line that a failure repeats.
const LAST_OUTPUT_CHARS: usize = 200;

/// Why something failed.
///
/// The last thing a process wrote often says what was wrong, but it can also
/// hold a secret or someone else's prompt. It is kept apart, so that it goes to
/// the operator (the stored failure, the event, and the log) and never into the
/// answer to a request.
pub(crate) struct Cause {
    pub(crate) summary: String,
    pub(crate) last_output: Option<String>,
}

impl From<String> for Cause {
    fn from(summary: String) -> Self {
        Self {
            summary,
            last_output: None,
        }
    }
}

impl Cause {
    /// Everything that is known, for the operator only.
    fn for_operator(&self) -> String {
        let Self {
            summary,
            last_output,
        } = self;
        match last_output {
            Some(line) => format!("{summary}; its last output was: {line}"),
            None => summary.clone(),
        }
    }
}

impl RunLoop {
    /// Record a failed start and decide what follows. Returns what to tell the
    /// waiters and the state to move to, which is `Disabled` once `max_restarts`
    /// starts have failed within `flap_window`. A start whose end nobody could
    /// confirm is recorded, but not one of them.
    ///
    /// Call it once the run is over, so that the verdict is the last line of
    /// its log. `run_id` is `None` for a start that never got that far.
    pub(crate) async fn conclude_failed_start(
        &mut self,
        run_id: Option<i64>,
        kind: FailureKind,
        cause: Cause,
    ) -> (StartFailure, ServiceState) {
        let limits = self.current_svc().auto_restart;
        let window = Duration::from_millis(limits.flap_window_ms);
        let now = Instant::now();
        self.last_failed_start = Some(now);
        let counts = kind.is_start_failure();
        if counts {
            self.start_failures.record(now);
        }
        let failures = self.start_failures.count(now, window);

        let (consequence, next) = if counts && failures >= limits.max_restarts {
            let starts = if failures == 1 { "start" } else { "starts" };
            let consequence = format!(
                "disabled after {failures} failed {starts} within {}",
                format_window(window)
            );
            let reason = disable_reason(kind);
            (Some(consequence), ServiceState::Disabled { reason })
        } else {
            (None, after_failed_start(kind, failures))
        };
        let message = match &consequence {
            Some(consequence) => format!("{}; {consequence}", cause.summary),
            None => cause.summary.clone(),
        };
        self.record_failure(run_id, kind, cause.for_operator(), consequence)
            .await;
        let failure = StartFailure {
            kind: match kind {
                FailureKind::HealthTimeout => StartFailureKind::HealthTimeout,
                FailureKind::Oom => StartFailureKind::Oom,
                _ => StartFailureKind::LaunchFailed,
            },
            message,
        };
        (failure, next)
    }

    /// Note that another service keeps this one off its private port. Like a lack
    /// of memory, that is no failure of this service, so it never counts towards
    /// the limit.
    ///
    /// It can go on for as long as the other service runs, and every request
    /// finds out again. It is recorded only if the last failure on record does
    /// not say it already, or it would push the others out of the history.
    pub(crate) async fn note_port_refusal(&mut self, by: &PortInUse) {
        self.last_port_refusal = Some(Instant::now());
        if self.reported_port_holder.as_ref() == Some(&by.service) {
            debug!(service = %self.init.identity.name, reason = %by, "start refused again");
            return;
        }
        self.record_failure(None, FailureKind::LaunchFailed, by.to_string(), None)
            .await;
        self.reported_port_holder = Some(by.service.clone());
    }

    /// How much longer a background start has to wait after a failed or a refused
    /// one. Neither changes how long the other makes it wait.
    pub(crate) fn background_retry_wait(&mut self, source: EnsureSource) -> Option<Duration> {
        if source != EnsureSource::BackgroundWatcher {
            return None;
        }
        let window = Duration::from_millis(self.current_svc().auto_restart.flap_window_ms);
        let now = Instant::now();
        let failures = self.start_failures.count(now, window) as usize;
        let wait = BACKGROUND_RETRY_WAITS[failures.clamp(1, BACKGROUND_RETRY_WAITS.len()) - 1];
        let after_failure = self.last_failed_start.map(|at| at + wait);
        let after_refusal = self.last_port_refusal.map(|at| at + PORT_RETRY_WAIT);
        after_failure
            .max(after_refusal)?
            .checked_duration_since(now)
            .filter(|left| !left.is_zero())
    }

    /// Whether a process that is gone went down with the daemon, which makes its
    /// exit no failure. Ctrl-C signals the whole process group, and systemd the
    /// whole control group unless `KillMode` says otherwise, so a child can be
    /// gone before its supervisor is asked to stop it.
    pub(crate) async fn went_down_with_daemon(
        &mut self,
        exit: &std::io::Result<WorkloadExit>,
    ) -> bool {
        let told_to_stop = self.deps.shutting_down.wait_for(|stopping| *stopping);
        let patience = match exit {
            Ok(exit) if is_stop_signal(exit) => SHUTDOWN_NOTICE_TIMEOUT,
            _ => Duration::ZERO,
        };
        matches!(
            tokio::time::timeout(patience, told_to_stop).await,
            Ok(Ok(_))
        )
    }

    /// Record that a service which was running is gone, or at least lost.
    pub(crate) async fn record_lost_run(&mut self, run_id: i64, confirmed: bool, cause: Cause) {
        let kind = if confirmed {
            FailureKind::Crashed
        } else {
            FailureKind::ExitUnconfirmed
        };
        self.record_failure(Some(run_id), kind, cause.for_operator(), None)
            .await;
    }

    /// Persist a failure, append it to the run's log, and publish it if it
    /// was a start that failed. The rest of the daemon learns of the others
    /// from the change of state.
    ///
    /// `consequence` is what the daemon does about it. The log and the event
    /// have it with the message, as a record of what happened. It is stored
    /// apart, because it stops being true once an operator steps in.
    pub(crate) async fn record_failure(
        &mut self,
        run_id: Option<i64>,
        kind: FailureKind,
        message: String,
        consequence: Option<String>,
    ) {
        self.reported_port_holder = None;
        let service = self.init.identity.name.clone();
        let service_id = self.init.service_id;

        // A start that never got a run is given one, or its reason would have
        // no place in the log.
        let run_id = match run_id {
            Some(id) => Some(id),
            None => allocate_run_id(&self.deps.db, service_id)
                .await
                .inspect_err(|e| warn!(%service, error = %e, "no run id for the failed start"))
                .ok(),
        };
        let at_ms = ananke_time::now_unix_ms();
        let row = ServiceFailure {
            service_id,
            run_id,
            at_ms,
            kind,
            message,
            consequence,
        };
        let message = row.verdict();
        warn!(%service, %kind, ?run_id, %message, "service failed");
        if let Some(run_id) = run_id {
            self.deps.batcher.push(LogLine {
                service_id,
                run_id,
                timestamp_ms: at_ms,
                stream: Stream::Daemon,
                line: format!("{kind}: {message}"),
            });
            self.deps.batcher.flush().await;
        }
        if let Err(e) = self.deps.db.insert_service_failure(&row).await {
            warn!(%service, error = %e, "failed to persist a service failure");
        }
        if kind.is_start_failure() {
            self.deps.events.publish(Event::StartFailed {
                service,
                kind,
                message,
                run_id,
                at_ms,
            });
        }
    }

    /// Note that the service is healthy again.
    pub(crate) async fn record_recovery(&self) {
        let now = ananke_time::now_unix_ms();
        if let Err(e) = self
            .deps
            .db
            .mark_service_recovered(self.init.service_id, now)
            .await
        {
            warn!(service = %self.init.identity.name, error = %e, "failed to persist a recovery");
        }
    }

    /// Describe how a workload ended, with the last thing it wrote. Waits for
    /// that to reach the log first, so that what is appended next comes after.
    pub(crate) async fn describe_exit(
        &mut self,
        run_id: i64,
        exit: &std::io::Result<WorkloadExit>,
        when: &str,
    ) -> Cause {
        let summary = match exit {
            Ok(WorkloadExit::Code(code)) => format!("the process exited with code {code} {when}"),
            Ok(WorkloadExit::Signal(signal)) => {
                format!("the process was killed by {} {when}", signal_name(*signal))
            }
            Err(e) => format!("lost track of the process {when}: {e}"),
        };
        Cause {
            summary,
            last_output: self.settle_output(run_id).await,
        }
    }

    /// Wait until everything the ended run wrote is in its log, and return the
    /// last line of it.
    pub(crate) async fn settle_output(&mut self, run_id: i64) -> Option<String> {
        let deadline = Instant::now() + OUTPUT_SETTLE_TIMEOUT;
        for pump in self.log_pumps.drain(..) {
            // On a timeout the pump is only detached, and keeps reading.
            let _ = tokio::time::timeout_at(deadline, pump).await;
        }
        self.deps.batcher.flush().await;
        let line = self
            .deps
            .db
            .last_log_line(self.init.service_id, run_id)
            .await
            .inspect_err(
                |e| warn!(service = %self.init.identity.name, error = %e, "reading the last log line failed"),
            )
            .ok()??;
        let line = line.trim();
        Some(match line.char_indices().nth(LAST_OUTPUT_CHARS) {
            Some((end, _)) => format!("{}…", &line[..end]),
            None => line.to_string(),
        })
    }
}

/// Where a failed start leaves a service that may try again. One that failed
/// at once is given a moment, longer each time. A health check that timed out
/// has taken minutes already, so the next request may try at once.
fn after_failed_start(kind: FailureKind, failures: u32) -> ServiceState {
    match kind {
        FailureKind::PlanFailed
        | FailureKind::LaunchFailed
        | FailureKind::ExitedEarly
        | FailureKind::ExitUnconfirmed => ServiceState::Failed {
            retry_count: u8::try_from(failures.saturating_sub(1)).unwrap_or(u8::MAX),
        },
        _ => ServiceState::Idle,
    }
}

fn disable_reason(kind: FailureKind) -> DisableReason {
    match kind {
        FailureKind::HealthTimeout => DisableReason::HealthTimeout,
        FailureKind::Oom => DisableReason::Oom,
        _ => DisableReason::LaunchFailed,
    }
}

/// Whether the process died of a signal that asks a program to stop, directly
/// or by the exit code that a shell or a container runtime makes of one.
fn is_stop_signal(exit: &WorkloadExit) -> bool {
    let signal = match exit {
        WorkloadExit::Signal(signal) => *signal,
        WorkloadExit::Code(code) => code - 128,
    };
    [libc::SIGHUP, libc::SIGINT, libc::SIGQUIT, libc::SIGTERM].contains(&signal)
}

fn signal_name(signal: i32) -> String {
    match nix::sys::signal::Signal::try_from(signal) {
        Ok(signal) => signal.as_str().to_string(),
        Err(_) => format!("signal {signal}"),
    }
}

/// A flap window as the config spells one.
fn format_window(window: Duration) -> String {
    let secs = window.as_secs();
    if secs > 0 && secs.is_multiple_of(60) {
        format!("{}m", secs / 60)
    } else {
        format!("{secs}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_and_signals_read_as_an_operator_writes_them() {
        assert_eq!(format_window(Duration::from_secs(1800)), "30m");
        assert_eq!(format_window(Duration::from_secs(90)), "90s");
        assert_eq!(signal_name(6), "SIGABRT");
        assert_eq!(signal_name(200), "signal 200");
    }

    #[test]
    fn a_stop_signal_is_told_from_other_ends() {
        for exit in [
            WorkloadExit::Signal(libc::SIGTERM),
            WorkloadExit::Signal(libc::SIGINT),
            WorkloadExit::Code(143),
        ] {
            assert!(is_stop_signal(&exit), "{exit:?}");
        }
        for exit in [
            WorkloadExit::Signal(libc::SIGKILL),
            WorkloadExit::Signal(libc::SIGABRT),
            WorkloadExit::Code(0),
            WorkloadExit::Code(1),
            WorkloadExit::Code(137),
        ] {
            assert!(!is_stop_signal(&exit), "{exit:?}");
        }
    }

    #[test]
    fn what_fails_at_once_backs_off_and_longer_each_time() {
        for kind in [
            FailureKind::PlanFailed,
            FailureKind::LaunchFailed,
            FailureKind::ExitedEarly,
        ] {
            for (failures, retry_count) in [(1, 0), (2, 1), (1000, 255)] {
                assert_eq!(
                    after_failed_start(kind, failures),
                    ServiceState::Failed { retry_count }
                );
            }
        }
        assert_eq!(
            after_failed_start(FailureKind::HealthTimeout, 1),
            ServiceState::Idle
        );
    }
}
