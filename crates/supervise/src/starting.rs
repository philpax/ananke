//! [`RunLoop`]'s `Starting` phase: spawn the child, pump its stdout/stderr,
//! race the health probe against an early exit or an incoming command, and
//! hand off to [`RunLoop::run_running_loop`] once it passes.

use std::time::{Duration, Instant};

use ananke_api::shared::FailureKind;
use tracing::{info, warn};

use crate::{
    RunLoop, STARTING_SIGTERM_GRACE, StartingOutcome, Step, drain,
    handle::{StartFailure, StartFailureKind, StartOutcome},
    health::{HealthConfig, HealthOutcome, wait_healthy},
    launch::launch_workload,
    logs::{spawn_pump_combined, spawn_pump_stderr, spawn_pump_stdout},
    state::{Event as StateEvent, ServiceState, transition},
    workload::{ManagedWorkload, WorkloadExit},
};

/// If a child dies with SIGKILL within this window from spawn, we treat it
/// as an OOM kill and bump the rolling safety factor for the next attempt.
const OOM_KILL_WINDOW: Duration = Duration::from_secs(30);

/// How long a child may still exit on its own after its health check timed
/// out. One that is failing slowly, such as in a driver that takes long to
/// give up on an allocation, then gets to say what went wrong instead of being
/// stopped with nothing but "timed out" to show for it.
const LATE_EXIT_GRACE: Duration = Duration::from_secs(10);

impl RunLoop {
    /// The whole Starting → Running → (Draining|Idle|Failed|Disabled)
    /// pipeline. State transitions within this body never escape back to the
    /// outer dispatcher; we only return when the child has been cleaned up and
    /// the next outer-loop state is either a terminal variant or Idle.
    pub(crate) async fn handle_active_lifecycle(&mut self) -> Step {
        // Pull the latest ServiceConfig for this spawn. The launch helper,
        // `HealthConfig`, and the per-command branches below all read fields
        // that a reload may have changed.
        let current = self.current_svc();
        // When the placement engine has run (`packed_for_spawn = Some`), use
        // its computed Allocation for rendering; `self.init.allocation` is
        // otherwise the placement-override source.
        let spawn_alloc = self
            .packed_for_spawn
            .as_ref()
            .map(|p| &p.allocation)
            .unwrap_or(&self.init.allocation);

        let port = &mut self.port;
        let launch = async {
            let (name, private_port) = (current.name.clone(), current.private_port);
            *port = Some(self.deps.config.hold_port(name, private_port)?);
            launch_workload(
                &current,
                spawn_alloc,
                self.packed_for_spawn.as_ref().map(|p| &p.args),
                self.init.service_id,
                &self.deps.system,
                &self.deps.db,
            )
            .await
        };
        let launched = match launch.await {
            Ok(l) => l,
            Err(e) => {
                let (failure, next) = self
                    .conclude_failed_start(None, FailureKind::LaunchFailed, e.to_string().into())
                    .await;
                self.fail_start(failure, next);
                return Step::Continue;
            }
        };

        let run_id = launched.run_id;
        let pid = launched.host_pid.unwrap_or(0);
        // Attribution walks a registered pid's descendants, and pid 0 is the
        // parent of init: registering it would sum the whole machine into
        // this service. A container whose host pid the runtime didn't report
        // is attributed by cgroup or not at all.
        if pid > 0 {
            self.deps
                .observation
                .register(&self.init.identity.name, pid as u32);
        }
        // A container's own cgroup, read back from its host pid. This is the
        // observed path rather than one derived from the runtime's
        // `--cgroup-parent` argument, so it is correct for any runtime,
        // cgroup driver, or rootless layout without being configured.
        // Attribution matches the subtree, so workers the runtime places
        // beside the main process are covered even when they are not its
        // descendants.
        let cgroup_parent = if current.container.is_some() {
            (pid > 0)
                .then(|| self.deps.system.proc.cgroup_path(pid as u32))
                .flatten()
                .map(Into::into)
        } else {
            current.tracking.cgroup_parent.clone()
        };
        if current.container.is_some() && cgroup_parent.is_none() {
            warn!(
                service = %self.init.identity.name,
                "container reported no readable cgroup; attribution falls back to the host pid's descendants"
            );
        }
        self.deps
            .observation
            .set_cgroup_parent(&self.init.identity.name, cgroup_parent);
        if launched.workload_kind == "container" {
            info!(
                service = %self.init.identity.name,
                container_id = %launched.container_id.as_deref().unwrap_or("<unknown>"),
                container_name = %launched.container_name.as_deref().unwrap_or("<unknown>"),
                command_line = %launched.command_line,
                "container workload launched"
            );
        }

        let spawn_time = Instant::now();
        let mut workload = launched.workload;

        self.set_running_ids(run_id, pid);

        let service_id = self.init.service_id;
        let batcher = &self.deps.batcher;
        self.log_pumps.clear();
        self.log_pumps.extend(
            workload
                .take_stdout()
                .map(|r| spawn_pump_stdout(r, service_id, run_id, batcher.clone())),
        );
        self.log_pumps.extend(
            workload
                .take_stderr()
                .map(|r| spawn_pump_stderr(r, service_id, run_id, batcher.clone())),
        );
        self.log_pumps.extend(
            workload
                .take_combined()
                .into_iter()
                .map(|r| spawn_pump_combined(r, service_id, run_id, batcher.clone())),
        );

        // When no health check path is configured, transition to Running
        // immediately after spawn.
        if let Some(http_path) = &current.health.http_path {
            let health_cfg = HealthConfig {
                url: format!("http://127.0.0.1:{}{}", current.private_port, http_path),
                probe_interval: Duration::from_millis(current.health.probe_interval_ms),
                timeout: Duration::from_millis(current.health.timeout_ms),
            };

            let mut health_task = tokio::spawn(wait_healthy(health_cfg));
            // Set once the health check has timed out, to when that is final.
            let mut give_up_at = None;

            let step = loop {
                tokio::select! {
                    exit = workload.wait() => {
                        // A workload that exits on its own never reaches the
                        // drain path, so nothing else would remove its
                        // container. Only on a confirmed exit, though: an
                        // `Err` is the runtime failing to answer, and
                        // removing on that would destroy a live container.
                        // The running row stays on an unconfirmed exit for the
                        // same reason; the mirror is cleared either way.
                        if exit.is_ok() {
                            if let Err(e) = workload.cleanup().await {
                                warn!(service = %self.init.identity.name, error = %e, "cleanup after early exit failed");
                            }
                            self.end_run(run_id).await;
                        } else {
                            self.clear_running_ids();
                        }
                        break self
                            .on_child_exit_during_start(exit, spawn_time, run_id, give_up_at.is_some())
                            .await;
                    }
                    outcome = &mut health_task, if give_up_at.is_none() => {
                        if matches!(outcome, Ok(HealthOutcome::TimedOut)) {
                            info!(service = %self.init.identity.name, "health timed out; waiting briefly for the child to exit on its own");
                            give_up_at = Some(tokio::time::Instant::now() + LATE_EXIT_GRACE);
                            continue;
                        }
                        match self.on_health_outcome(outcome, &mut workload, run_id).await {
                            StartingOutcome::Continue => {}
                            StartingOutcome::Break => break Step::Continue,
                            StartingOutcome::Exit => break Step::Exit,
                        }
                    }
                    _ = async {
                        match give_up_at {
                            Some(at) => tokio::time::sleep_until(at).await,
                            None => std::future::pending().await,
                        }
                    } => {
                        let timed_out = Ok(HealthOutcome::TimedOut);
                        match self.on_health_outcome(timed_out, &mut workload, run_id).await {
                            StartingOutcome::Continue => {}
                            StartingOutcome::Break => break Step::Continue,
                            StartingOutcome::Exit => break Step::Exit,
                        }
                    }
                    cmd = self.rx.recv() => {
                        match self.on_starting_command(cmd, &mut workload, run_id).await {
                            StartingOutcome::Continue => {}
                            StartingOutcome::Break => break Step::Continue,
                            StartingOutcome::Exit => break Step::Exit,
                        }
                    }
                }
            };
            // Dropping the handle would only detach the probe, which would
            // then poll the port of whatever run comes next.
            health_task.abort();
            step
        } else {
            // No health check: transition to Running immediately.
            match self
                .on_health_outcome(Ok(HealthOutcome::Healthy), &mut workload, run_id)
                .await
            {
                StartingOutcome::Continue | StartingOutcome::Break => Step::Continue,
                StartingOutcome::Exit => Step::Exit,
            }
        }
    }

    /// Abandon a start that someone asked to stop, while its child is alive:
    /// kill the child, end the run, and fail the start. It did not go wrong, so
    /// it does not count as a failure.
    pub(crate) async fn abort_start(
        &mut self,
        workload: &mut ManagedWorkload,
        run_id: i64,
        failure: StartFailure,
        next: ServiceState,
    ) {
        self.stop_starting_child(workload, run_id).await;
        self.fail_start(failure, next);
    }

    /// As [`Self::abort_start`], for a start that did go wrong.
    async fn give_up_start(
        &mut self,
        workload: &mut ManagedWorkload,
        run_id: i64,
        kind: FailureKind,
        cause: String,
    ) {
        self.stop_starting_child(workload, run_id).await;
        self.settle_output(run_id).await;
        let (failure, next) = self
            .conclude_failed_start(Some(run_id), kind, cause.into())
            .await;
        self.fail_start(failure, next);
    }

    /// Kill the child of a start and end its run. Every exit from Starting that
    /// finds the child alive goes through here and then [`Self::fail_start`],
    /// so none can leave the run, its reservation, or a waiter behind.
    async fn stop_starting_child(&mut self, workload: &mut ManagedWorkload, run_id: i64) {
        drain::sigterm_then_sigkill(workload, STARTING_SIGTERM_GRACE).await;
        self.run_shutdown_command().await;
        self.end_run(run_id).await;
    }

    /// Fail a start with no child left to kill: release its memory accounting,
    /// move to `next`, and tell the waiters why. The state moves first, so a
    /// waiter that reacts at once finds the supervisor already in `next`.
    fn fail_start(&mut self, failure: StartFailure, next: ServiceState) {
        self.release_memory();
        self.set_state(next);
        if let Some(bus) = self.start_bus_carry.take() {
            let _ = bus.send(StartOutcome::Err(failure));
        }
    }

    /// Workload exited while we were still in Starting (before the health
    /// probe passed). Detects OOM, updates state, and notifies waiters.
    async fn on_child_exit_during_start(
        &mut self,
        exit: std::io::Result<WorkloadExit>,
        spawn_time: Instant,
        run_id: i64,
        after_deadline: bool,
    ) -> Step {
        if self.went_down_with_daemon(&exit).await {
            let failure = StartFailure {
                kind: StartFailureKind::Disabled,
                message: "supervisor shutting down".into(),
            };
            self.fail_start(failure, ServiceState::Stopped);
            return Step::Exit;
        }
        // Detect OOM kill: workload died within 30 s from a SIGKILL (native
        // process only — containers report a numeric code, and runtime OOM is
        // surfaced via the exit code, not a signal).
        let was_sigkill = matches!(exit, Ok(WorkloadExit::Signal(sig)) if sig == libc::SIGKILL);
        let kind = if spawn_time.elapsed() < OOM_KILL_WINDOW && was_sigkill {
            FailureKind::Oom
        } else {
            FailureKind::ExitedEarly
        };
        let when = if after_deadline {
            "just after its health check timed out"
        } else {
            "before its health check passed"
        };
        let mut cause = self.describe_exit(run_id, &exit, when).await;
        if kind == FailureKind::Oom {
            // The next start is re-estimated with the bumped safety factor.
            self.deps
                .rolling
                .bump_for_oom_retry(&self.init.identity.name);
            cause.summary = format!(
                "OOM kill; the next start reserves more memory ({})",
                cause.summary
            );
        }
        let (failure, next) = self.conclude_failed_start(Some(run_id), kind, cause).await;
        self.fail_start(failure, next);
        Step::Continue
    }

    /// Handle the result of the health probe task. On Healthy we transition
    /// to Running and notify waiters; on other outcomes we tear the child
    /// down and update state.
    pub(crate) async fn on_health_outcome(
        &mut self,
        outcome: Result<HealthOutcome, tokio::task::JoinError>,
        workload: &mut ManagedWorkload,
        run_id: i64,
    ) -> StartingOutcome {
        match outcome {
            Ok(HealthOutcome::Healthy) => {
                // First, so that whoever sees it running sees no error.
                self.record_recovery().await;
                let next = transition(&self.read_state(), StateEvent::HealthPassed);
                self.set_state(next);
                // The child answered, so its weights are resident and any
                // memory peak sampled from here on is a peak of the whole
                // model rather than of a partial load. This holds because
                // llama.cpp flips `is_ready` only after `load_model` returns
                // and 503s every endpoint until then; an older build that
                // whitelisted `/v1/models` during loading would quietly turn
                // this into "the HTTP server bound".
                self.rolling_base.run_became_ready();

                // Reset the idle window at the moment the service becomes
                // ready. Without this, a stale `last_activity` (left over
                // from the request that preceded the most recent drain) can
                // make the idle deadline already elapsed on the first poll
                // of `run_running_loop`'s select, racing the waiter's
                // post-`await_ensure` ping and draining the freshly-spawned
                // child before it can serve the request that started it.
                *self.init.last_activity.lock() = tokio::time::Instant::now();

                if let Some(bus) = self.start_bus_carry.take() {
                    let _ = bus.send(StartOutcome::Ok);
                }

                self.run_running_loop(workload, run_id).await
            }
            Ok(HealthOutcome::TimedOut) => {
                let health = self.current_svc().health;
                let cause = format!(
                    "the health check on {} did not pass within {:?}",
                    health.http_path.unwrap_or_default(),
                    Duration::from_millis(health.timeout_ms),
                );
                self.give_up_start(workload, run_id, FailureKind::HealthTimeout, cause)
                    .await;
                StartingOutcome::Break
            }
            // The probe panicked: it is only aborted once this run has left
            // Starting. The run is over but the supervisor is not, so fail
            // the start and keep serving the handle. Exiting the task here
            // would strand every later command.
            Err(e) => {
                let cause = format!("the health probe ended without a verdict: {e}");
                self.give_up_start(workload, run_id, FailureKind::LaunchFailed, cause)
                    .await;
                StartingOutcome::Break
            }
        }
    }
}
