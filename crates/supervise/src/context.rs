//! [`RunLoop`]'s basic constructor and small state-mirror accessors shared by
//! every phase: reading/writing the lifecycle state, the run/pid mirror, the
//! allocation-changed event, and the two teardown helpers (shutdown command,
//! drain-complete bookkeeping) every phase calls into.

use std::{sync::Arc, time::Duration};

use ananke_allocator::AllocationTable;
use ananke_api::events::Event;
use ananke_config::validate::ServiceConfig;
use ananke_db::Database;
use parking_lot::Mutex as SyncMutex;
use smol_str::SmolStr;
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::{
    RunLoop,
    flap::FlapHistory,
    handle::{EnsureSource, MirroredState, SupervisorCommand, SupervisorDeps, SupervisorInit},
    rolling::RollingBase,
    state::ServiceState,
};

/// Upper bound for a command service's optional `shutdown_command`.
/// Long enough for a `docker stop` (default 10s docker grace + slack)
/// but short enough that a hung shutdown doesn't block the drain
/// forever. A timeout escalates to SIGKILL of the shutdown child.
const SHUTDOWN_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

/// How long [`RunLoop::end_run`] waits for a device sample that no longer
/// counts the reaped child. A sample takes milliseconds; the bound only
/// matters if the sampler is stuck, and then the snapshot it has stands.
const SNAPSHOT_REFRESH_TIMEOUT: Duration = Duration::from_secs(1);

impl RunLoop {
    pub(crate) fn new(
        init: SupervisorInit,
        boot_svc: ServiceConfig,
        deps: SupervisorDeps,
        rx: mpsc::Receiver<SupervisorCommand>,
        mirror: Arc<SyncMutex<MirroredState>>,
    ) -> Self {
        // `spawn_supervisor` already seeds the initial state; the explicit
        // write here is defensive in case the caller reused a handle's mirror.
        *mirror.lock() = MirroredState::initial(init.disabled);
        Self {
            init,
            deps,
            rx,
            mirror,
            start_bus_carry: None,
            pending_ensure_bus: None,
            pending_ensure_source: EnsureSource::default(),
            queued_watch: Vec::new(),
            queued_pledges: AllocationTable::new(),
            queue_wait: None,
            packed_for_spawn: None,
            port: None,
            start_failures: FlapHistory::default(),
            last_failed_start: None,
            last_port_refusal: None,
            reported_port_holder: None,
            log_pumps: Vec::new(),
            rolling_base: RollingBase::default(),
            boot_svc,
            auto_restart_history: FlapHistory::default(),
            restart_pending: false,
            deferred_ensure: None,
        }
    }

    /// Read the current lifecycle phase from the shared mirror.
    pub(crate) fn read_state(&self) -> ServiceState {
        self.mirror.lock().state.clone()
    }

    /// Resolve the latest `ServiceConfig` for this supervisor's service.
    ///
    /// Reads from the live [`ConfigManager`]'s arc-swapped effective config so
    /// that `PUT /api/config` edits (priority, context, override_tensor,
    /// idle_timeout, sampling, etc.) reach already-spawned supervisors the
    /// next time they hit the spawn or eviction path. Falls back to the
    /// boot-time snapshot if the service has been removed from the config —
    /// the reload reconciler will shut the supervisor down shortly, but we
    /// want any lookups in the interim to return a sensible value rather
    /// than panicking. The returned `ServiceConfig` is cloned so the
    /// arc-swap guard is released before any `.await`.
    pub(crate) fn current_svc(&self) -> ServiceConfig {
        let eff = self.deps.config.effective();
        let mut svc = eff
            .services
            .iter()
            .find(|s| s.name == self.init.identity.name)
            .cloned()
            .unwrap_or_else(|| self.boot_svc.clone());
        // A child stays on the port it was launched on.
        if let Some(port) = &self.port {
            svc.private_port = port.port();
        }
        svc
    }

    pub(crate) fn set_state(&mut self, new_state: ServiceState) {
        let prior_state = {
            let mut m = self.mirror.lock();
            let prior = m.state.clone();
            m.state = new_state.clone();
            prior
        };
        self.deps.mirror_changed.notify();
        info!(
            service = %self.init.identity.name,
            from = %prior_state.name(),
            to = %new_state.name(),
            "state transition"
        );
        self.deps.events.publish(Event::StateChanged {
            service: self.init.identity.name.clone(),
            from: prior_state.kind(),
            to: new_state.kind(),
            disabled_reason: new_state.disabled_reason(),
            at_ms: ananke_tracking::now_unix_ms(),
        });
    }

    /// Stamp `run_id` + `pid` into the shared mirror. Called once per spawn,
    /// right after `insert_running_row` assigns the run_id, so every
    /// `SupervisorHandle::peek()` from that point sees the identifiers.
    pub(crate) fn set_running_ids(&mut self, run_id: i64, pid: i32) {
        {
            let mut m = self.mirror.lock();
            m.run_id = Some(run_id);
            m.pid = Some(pid);
        }
        self.deps.mirror_changed.notify();
    }

    /// Clear `run_id` + `pid` from the shared mirror. Called from every
    /// teardown path (drain complete, child exited, eviction, etc.) alongside
    /// the `delete_running_row` DB update, so peeks don't keep reporting a
    /// stale child. Prefer [`Self::end_run`] at call sites that need both.
    pub(crate) fn clear_running_ids(&mut self) {
        {
            let mut m = self.mirror.lock();
            m.run_id = None;
            m.pid = None;
        }
        self.deps.mirror_changed.notify();
    }

    /// Store or clear the operator's disable, so it outlives a daemon
    /// restart. Written here, in command order, rather than by the caller:
    /// a racing enable and disable then cannot leave the database
    /// disagreeing with the state. Called before the transition, so a
    /// failure leaves both unchanged.
    pub(crate) async fn persist_operator_disable(&self, disabled: bool) -> Result<(), String> {
        let db = &self.deps.db;
        let name = &self.init.identity.name;
        let result = if disabled {
            db.mark_service_disabled(name, ananke_time::now_unix_ms())
                .await
        } else {
            db.clear_service_disabled(name).await.map(|_| ())
        };
        result.map_err(|e| {
            warn!(service = %name, error = %e, disabled, "storing the operator disable failed");
            e.to_string()
        })
    }

    /// Combined teardown: delete the DB `running_services` row, clear the
    /// mirror's `run_id` + `pid`, and re-sample the devices. Call it once the
    /// child is reaped, and not for an exit the runtime could not confirm: that
    /// run's row has to stay for orphan recovery.
    ///
    /// The re-sample is what lets a start that follows at once see the
    /// memory this child freed. Placement takes the smaller of NVML's free
    /// figure and the pledge book's, and the cadence sample can be up to two
    /// seconds old: without it, stopping a service that fills most of a GPU
    /// and starting it (or `restart`) failed with "weights do not fit" on an
    /// empty card, with no peer to evict.
    pub(crate) async fn end_run(&mut self, run_id: i64) {
        delete_running_row(&self.deps.db, self.init.service_id, run_id).await;
        self.clear_running_ids();
        self.deps.snapshot.refresh(SNAPSHOT_REFRESH_TIMEOUT).await;
    }

    /// Publish an `AllocationChanged` event reflecting the current state of
    /// this service's entry in the allocation table. Called after every
    /// reserve, drain, or eviction that touches our row.
    pub(crate) fn emit_allocation_changed(&self) {
        publish_pledge(&self.deps, &self.init.identity.name);
    }

    /// Run a command-template service's `shutdown_command`, if any, after
    /// the normal SIGTERM/SIGKILL pipeline completes. No-op for llama-cpp
    /// services and for command services without a shutdown command.
    ///
    /// Gives the shutdown child a bounded window to exit; logs (but does
    /// not propagate) failures — a drain is already terminal and the
    /// caller can't usefully recover from a shutdown-command error.
    pub(crate) async fn run_shutdown_command(&self) {
        let svc = self.current_svc();
        let Some(render_result) = crate::spawn::render_shutdown_argv(&svc, &self.init.allocation)
        else {
            return;
        };
        let cfg = match render_result {
            Ok(c) => c,
            Err(e) => {
                warn!(
                    service = %self.init.identity.name,
                    error = %e,
                    "shutdown_command placeholder substitution failed; skipping"
                );
                return;
            }
        };
        info!(service = %self.init.identity.name, binary = %cfg.binary, "drain: running shutdown_command");
        let mut child = match self.deps.system.process_spawner.spawn(&cfg).await {
            Ok(c) => c,
            Err(e) => {
                warn!(service = %self.init.identity.name, error = %e, "shutdown_command spawn failed");
                return;
            }
        };
        match tokio::time::timeout(SHUTDOWN_COMMAND_TIMEOUT, child.wait()).await {
            Ok(Ok(status)) => {
                if !status.success() {
                    warn!(
                        service = %self.init.identity.name,
                        ?status,
                        "shutdown_command exited non-zero"
                    );
                }
            }
            Ok(Err(e)) => {
                warn!(service = %self.init.identity.name, error = %e, "shutdown_command wait failed");
            }
            Err(_) => {
                warn!(
                    service = %self.init.identity.name,
                    timeout_s = SHUTDOWN_COMMAND_TIMEOUT.as_secs(),
                    "shutdown_command timed out; SIGKILLing it"
                );
                let _ = child.sigkill().await;
            }
        }
    }

    /// Remove this service's reservation, clear observation, and finalise the
    /// rolling correction. Used when the child exits or is drained back to
    /// Idle. Logs nothing itself; callers emit the tracing event that fits
    /// their context.
    pub(crate) fn record_drain_complete(&mut self) {
        self.record_rolling_observation();
        self.release_memory();
    }

    /// Drop this service's reservation, observed usage, and private port. A
    /// live child still holds them, so kill it first: a peer admitted against a
    /// reservation released early is packed on top of it. Acknowledge a drain
    /// only afterwards, as a peer that waits for it may start on the same port.
    pub(crate) fn release_memory(&mut self) {
        self.port = None;
        self.deps.observation.clear(&self.init.identity.name);
        self.deps
            .allocations
            .lock()
            .remove(&self.init.identity.name);
        self.emit_allocation_changed();
    }
}

pub use ananke_placement::slot_to_key;

/// Publish an `AllocationChanged` event with what `name` has pledged now.
pub(crate) fn publish_pledge(deps: &SupervisorDeps, name: &SmolStr) {
    let reservations: std::collections::BTreeMap<String, u64> = deps
        .allocations
        .lock()
        .get(name)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|(slot, mb)| (slot_to_key(&slot), mb * 1024 * 1024))
        .collect();
    deps.events.publish(Event::AllocationChanged {
        service: name.clone(),
        reservations,
        at_ms: ananke_tracking::now_unix_ms(),
    });
}

/// Delete the `running_services` row for `(service_id, run_id)` if present.
async fn delete_running_row(db: &Database, service_id: i64, run_id: i64) {
    if let Err(e) = db.delete_running(service_id, run_id).await {
        warn!(error = %e, "running_services delete failed");
    }
}
