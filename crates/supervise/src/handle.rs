//! The supervisor's client-facing entry point: the command/response types
//! exchanged over its mailbox, [`SupervisorHandle`] itself, and
//! [`spawn_supervisor`], which starts the actor task and returns a handle to it.

use std::{collections::BTreeMap, sync::Arc};

use ananke_config::{DeviceSlot, validate::ServiceConfig};
use ananke_db::{Database, logs::BatcherHandle};
use ananke_devices::Allocation;
use ananke_events::{ChangeSignal, EventBus};
use ananke_observation::ObservationTable;
use ananke_proxy::InflightCounter;
use ananke_tracking::rolling::RollingTable;
use parking_lot::Mutex as SyncMutex;
use smol_str::SmolStr;
use tokio::{
    sync::{mpsc, watch},
    task::JoinHandle,
};

use crate::{
    KillHandle, ensure::EnsureFailure, estimate_cache::EstimateCacheHandle,
    registry::SupervisorRegistry, run, state::ServiceState,
};

/// Distinguishes who initiated an `Ensure` command. The yield rule that
/// prevents a persistent service from evicting a running on-demand peer
/// applies only to background-watcher re-ensures; user-driven requests must
/// be allowed to evict idle non-persistent peers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnsureSource {
    /// Initiated by an incoming user request (e.g. an OpenAI API call or a
    /// boot-time provision that reflects explicit operator intent).
    UserRequest,
    /// Initiated by the background persistent-service watcher, which reclaims
    /// idle VRAM but must not fight active on-demand traffic for it.
    #[default]
    BackgroundWatcher,
}

#[derive(Debug)]
pub enum SupervisorCommand {
    Shutdown {
        ack: tokio::sync::oneshot::Sender<()>,
    },
    /// Ensure the service is started (or starting). Returns a broadcast
    /// receiver the caller can await for the start outcome. If the
    /// start queue is full, returns `EnsureResponse::QueueFull` via the
    /// single-shot `ack`.
    Ensure {
        ack: tokio::sync::oneshot::Sender<EnsureResponse>,
        source: EnsureSource,
    },
    /// Record that a request was served; resets the idle timer.
    ActivityPing,
    /// Enter the full drain pipeline for eviction / idle timeout / user-kill.
    BeginDrain {
        reason: crate::drain::DrainReason,
        ack: tokio::sync::oneshot::Sender<()>,
    },
    /// Balloon-resolver fast-path: 5 s SIGTERM grace then SIGKILL.
    FastKill {
        reason: crate::drain::DrainReason,
        ack: tokio::sync::oneshot::Sender<()>,
    },
    /// Re-enable a disabled service, returning it to Idle.
    Enable {
        ack: tokio::sync::oneshot::Sender<EnableResult>,
    },
    /// Administratively disable a running or idle service.
    Disable {
        ack: tokio::sync::oneshot::Sender<DisableResult>,
    },
    /// The time-to-first-token stall watchdog observed a proxied request that
    /// stayed in-flight past its timeout without producing a token. `run_id`
    /// is the run the stalled request was forwarded to; the handler ignores
    /// the command unless it still matches the current run, so a stall from an
    /// already-replaced run can't restart a healthy fresh one. Fire-and-forget
    /// (no ack): the request path sends it and moves on.
    WatchdogStall { run_id: i64 },
}

/// Result of a `SupervisorCommand::Enable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnableResult {
    /// Was `Disabled`; now `Idle`.
    Enabled,
    /// Already in a non-disabled state (Idle, Running, etc.).
    NotDisabled,
    /// Clearing the stored disable failed; the state is unchanged.
    PersistFailed(String),
}

/// Result of a `SupervisorCommand::Disable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisableResult {
    /// Transitioned to `Disabled`.
    Disabled,
    /// Was already `Disabled`; no change.
    AlreadyDisabled,
    /// Storing the disable failed; the state is unchanged.
    PersistFailed(String),
}

#[derive(Debug)]
pub enum EnsureResponse {
    /// Service is already running; proceed directly.
    AlreadyRunning,
    /// Service is idle/starting; subscribe and wait.
    Waiting {
        rx: tokio::sync::broadcast::Receiver<StartOutcome>,
    },
    /// Start queue is full; reject with 503.
    QueueFull,
    /// Service cannot be started right now; the variant carries the
    /// semantic reason so callers don't have to sniff the message.
    Unavailable(EnsureFailure),
}

#[derive(Debug, Clone)]
pub enum StartOutcome {
    Ok,
    Err(StartFailure),
}

#[derive(Debug, Clone)]
pub struct StartFailure {
    pub kind: StartFailureKind,
    pub message: String,
}

#[derive(Debug, Clone)]
pub enum StartFailureKind {
    NoFit,
    LaunchFailed,
    HealthTimeout,
    Disabled,
    Oom,
    /// The request stayed parked in the queue for [`QUEUE_BLOCKED_GRACE`]
    /// without a single peer idling. The structured `busy_peers` list
    /// (rather than a freeform message) lets the wire layer render each
    /// blocker on its own and lets clients programmatically detect
    /// "blocked by `X`" if they want to.
    Blocked {
        busy_peers: Vec<smol_str::SmolStr>,
    },
}

/// The full outward-visible state of a supervisor. Always synthesised from
/// the shared [`MirroredState`] plus the handle's name — there is no separate
/// "async snapshot" path, because the supervisor's phase / run_id / pid all
/// live in one lock-free cell that readers can inspect directly.
#[derive(Debug, Clone)]
pub struct SupervisorSnapshot {
    pub name: smol_str::SmolStr,
    pub state: ServiceState,
    pub run_id: Option<i64>,
    pub pid: Option<i32>,
}

/// Shared cell holding every piece of supervisor state that is readable from
/// outside the task. The supervisor task is the sole writer; `SupervisorHandle`
/// is a reader. One source of truth, rather than a `ServiceState` mirror and a
/// `Snapshot` mailbox command kept in sync with each other.
#[derive(Debug, Clone, Default)]
pub(crate) struct MirroredState {
    pub(crate) state: ServiceState,
    pub(crate) run_id: Option<i64>,
    pub(crate) pid: Option<i32>,
}

impl MirroredState {
    /// The state a new supervisor starts in: `Idle`, or `Disabled {
    /// UserDisabled }` when restoring an operator disable.
    pub(crate) fn initial(disabled: bool) -> Self {
        let mut m = Self::default();
        if disabled {
            m.state = crate::state::ServiceState::Disabled {
                reason: crate::state::DisableReason::UserDisabled,
            };
        }
        m
    }
}

pub struct SupervisorHandle {
    pub name: smol_str::SmolStr,
    tx: mpsc::Sender<SupervisorCommand>,
    join: tokio::sync::Mutex<Option<JoinHandle<()>>>,
    /// Sole source of truth for the supervisor's state, shared between the
    /// task and every handle. Locked reads are non-blocking
    /// (`parking_lot::Mutex`) and never go through the command channel, so
    /// it's safe to call these from inside another supervisor's
    /// `handle_idle_ensure` or the eviction planner.
    mirror: Arc<SyncMutex<MirroredState>>,
    /// Drains and kills that were asked for and have not finished; see
    /// [`Self::is_draining`]. Each has the claim that it makes room for, if
    /// there is one; see [`Self::leaves_for`].
    drains: Arc<SyncMutex<Vec<Option<SmolStr>>>>,
    /// See [`Self::note_handed_over`].
    handed_over: SyncMutex<HandedOver>,
}

/// How much of what the run `run_id` uses its evictors' pledges cover, in MiB.
#[derive(Default)]
struct HandedOver {
    run_id: Option<i64>,
    covered: BTreeMap<DeviceSlot, u64>,
}

/// Marks a service as leaving for as long as it is held.
pub struct DrainNotice {
    drains: Arc<SyncMutex<Vec<Option<SmolStr>>>>,
    claim: Option<SmolStr>,
}

impl Drop for DrainNotice {
    fn drop(&mut self) {
        let mut drains = self.drains.lock();
        if let Some(i) = drains.iter().position(|claim| *claim == self.claim) {
            drains.swap_remove(i);
        }
    }
}

impl SupervisorHandle {
    /// Build a registry-presence-only handle for unit tests that exercise
    /// pure-data logic against a `ServiceRegistry` (e.g. the balloon
    /// resolver's contention pick) without standing up a real supervisor
    /// task. The returned handle's mailbox is closed — anything that
    /// actually sends a command to it will silently drop or error, which
    /// is precisely the no-op behaviour those tests want.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn stub_for_test() -> Self {
        let (tx, _rx) = mpsc::channel(1);
        Self {
            name: smol_str::SmolStr::new(""),
            tx,
            join: tokio::sync::Mutex::new(None),
            mirror: Arc::new(SyncMutex::new(MirroredState::default())),
            drains: Arc::default(),
            handed_over: SyncMutex::default(),
        }
    }

    /// Like [`Self::stub_for_test`], but reporting `snapshot`, for a test that
    /// needs a combination no real supervisor should produce.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn stub_reporting(snapshot: SupervisorSnapshot) -> Self {
        let stub = Self::stub_for_test();
        *stub.mirror.lock() = MirroredState {
            state: snapshot.state,
            run_id: snapshot.run_id,
            pid: snapshot.pid,
        };
        Self {
            name: snapshot.name,
            ..stub
        }
    }

    /// Like [`Self::stub_for_test`], but hands back the mailbox receiver so a
    /// test can assert on the commands the handle was sent. Use this when the
    /// behaviour under test *is* the command dispatch (e.g. "does the balloon
    /// watchdog actually fast-kill?"); `stub_for_test`'s closed mailbox
    /// silently swallows commands and would make such a test vacuous.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn stub_with_mailbox() -> (Self, mpsc::Receiver<SupervisorCommand>) {
        let (tx, rx) = mpsc::channel(8);
        (
            Self {
                name: smol_str::SmolStr::new(""),
                tx,
                join: tokio::sync::Mutex::new(None),
                mirror: Arc::new(SyncMutex::new(MirroredState::default())),
                drains: Arc::default(),
                handed_over: SyncMutex::default(),
            },
            rx,
        )
    }

    /// Give a stub a current run, as a service that is up has.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn set_run_for_test(&self, run_id: i64) {
        self.mirror.lock().run_id = Some(run_id);
    }

    pub async fn shutdown(&self) {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        let _ = self
            .tx
            .send(SupervisorCommand::Shutdown { ack: ack_tx })
            .await;
        let _ = ack_rx.await;
        if let Some(handle) = self.join.lock().await.take() {
            let _ = handle.await;
        }
    }

    /// Whether the supervisor's task is over, however it ended. Whatever its
    /// state or a pledge still says about the service is out of date then.
    pub fn has_ended(&self) -> bool {
        self.tx.is_closed()
    }

    /// Non-blocking full snapshot of the supervisor's state, pid, and run_id.
    /// Always succeeds — the data lives in an always-present mirror cell,
    /// not in the supervisor task's local variables.
    pub fn peek(&self) -> SupervisorSnapshot {
        let m = self.mirror.lock();
        SupervisorSnapshot {
            name: self.name.clone(),
            state: m.state.clone(),
            run_id: m.run_id,
            pid: m.pid,
        }
    }

    /// Shorthand for [`Self::peek`] when only the lifecycle phase is needed.
    pub fn peek_state(&self) -> ServiceState {
        self.mirror.lock().state.clone()
    }

    pub async fn ensure(&self, source: EnsureSource) -> Option<EnsureResponse> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(SupervisorCommand::Ensure {
                ack: ack_tx,
                source,
            })
            .await
            .ok()?;
        ack_rx.await.ok()
    }

    pub fn ping(&self) {
        let _ = self.tx.try_send(SupervisorCommand::ActivityPing);
    }

    /// Signal that a proxied request forwarded to `run_id` stalled without a
    /// first response frame. Non-blocking and best-effort: if the mailbox is
    /// full the command is dropped; a later stalled request (or the drain the
    /// first accepted command initiates) covers the gap. The Running handler
    /// ignores the command unless `run_id` still matches the current run.
    pub fn watchdog_stall(&self, run_id: i64) {
        let _ = self
            .tx
            .try_send(SupervisorCommand::WatchdogStall { run_id });
    }

    /// Whether the service has been told to stop and has not finished.
    ///
    /// The state alone answers too late: a command waits in the mailbox
    /// while the task is busy launching, and a start being aborted reports
    /// `Starting` until its child is gone.
    pub fn is_draining(&self) -> bool {
        !self.drains.lock().is_empty() || self.peek_state() == ServiceState::Draining
    }

    /// Mark the service as leaving ahead of the [`Self::begin_drain`] that
    /// makes it so, for a caller that has already given its memory away.
    pub fn announce_drain(&self) -> DrainNotice {
        self.announce(None)
    }

    /// [`Self::announce_drain`] for a service that makes room for `claim`, a
    /// key of the allocation table.
    pub fn announce_eviction(&self, claim: &SmolStr) -> DrainNotice {
        self.announce(Some(claim.clone()))
    }

    fn announce(&self, claim: Option<SmolStr>) -> DrainNotice {
        self.drains.lock().push(claim.clone());
        DrainNotice {
            drains: self.drains.clone(),
            claim,
        }
    }

    /// Whether the service is on its way out to make room for `claim`.
    pub fn leaves_for(&self, claim: &SmolStr) -> bool {
        self.drains.lock().iter().flatten().any(|c| c == claim)
    }

    /// Note that an evictor's pledge covers `covered` of what this service
    /// uses, so that a pledge which follows the service's use leaves it out.
    /// Call it under the hold of the table lock that hands the pledge over.
    ///
    /// It counts for the current run only: a later run has a pledge of its own.
    /// Nothing is noted before the first run has an id, and the memory may then
    /// be pledged twice until the service has stopped. Returns the run it was
    /// noted for.
    pub(crate) fn note_handed_over(&self, covered: &BTreeMap<DeviceSlot, u64>) -> Option<i64> {
        let run_id = self.peek().run_id?;
        let mut handed_over = self.handed_over.lock();
        if handed_over.run_id != Some(run_id) {
            *handed_over = HandedOver {
                run_id: Some(run_id),
                covered: BTreeMap::new(),
            };
        }
        for (slot, mb) in covered {
            *handed_over.covered.entry(slot.clone()).or_default() += mb;
        }
        Some(run_id)
    }

    /// Take back what [`Self::note_handed_over`] noted for `run_id`, because
    /// the evictor gave its claim up. Call it under the hold of the table lock
    /// that returns the pledge.
    pub(crate) fn withdraw_handed_over(&self, run_id: i64, covered: &BTreeMap<DeviceSlot, u64>) {
        let mut handed_over = self.handed_over.lock();
        if handed_over.run_id != Some(run_id) {
            return;
        }
        for (slot, mb) in covered {
            if let Some(noted) = handed_over.covered.get_mut(slot) {
                *noted = noted.saturating_sub(*mb);
            }
        }
    }

    /// How many MiB of what the current run uses on `slot` evictors cover.
    pub fn handed_over_mb(&self, slot: &DeviceSlot) -> u64 {
        let run_id = self.peek().run_id;
        let handed_over = self.handed_over.lock();
        if run_id.is_none() || handed_over.run_id != run_id {
            return 0;
        }
        handed_over.covered.get(slot).copied().unwrap_or(0)
    }

    pub async fn begin_drain(&self, reason: crate::drain::DrainReason) {
        let _notice = self.announce_drain();
        let (ack, rx) = tokio::sync::oneshot::channel();
        let _ = self
            .tx
            .send(SupervisorCommand::BeginDrain { reason, ack })
            .await;
        let _ = rx.await;
    }

    pub async fn fast_kill(&self, reason: crate::drain::DrainReason) {
        let _notice = self.announce_drain();
        let (ack, rx) = tokio::sync::oneshot::channel();
        let _ = self
            .tx
            .send(SupervisorCommand::FastKill { reason, ack })
            .await;
        let _ = rx.await;
    }

    pub async fn enable(&self) -> EnableResult {
        let (ack, rx) = tokio::sync::oneshot::channel();
        let _ = self.tx.send(SupervisorCommand::Enable { ack }).await;
        // A stopped supervisor wrote nothing; don't report success.
        rx.await
            .unwrap_or_else(|_| EnableResult::PersistFailed(SUPERVISOR_STOPPED.into()))
    }

    pub async fn disable(&self) -> DisableResult {
        let _notice = self.announce_drain();
        let (ack, rx) = tokio::sync::oneshot::channel();
        let _ = self.tx.send(SupervisorCommand::Disable { ack }).await;
        rx.await
            .unwrap_or_else(|_| DisableResult::PersistFailed(SUPERVISOR_STOPPED.into()))
    }
}

#[async_trait::async_trait]
impl KillHandle for SupervisorHandle {
    async fn fast_kill(&self, reason: crate::drain::DrainReason) {
        self.fast_kill(reason).await;
    }

    fn is_draining(&self) -> bool {
        self.is_draining()
    }

    fn leaves_for(&self, claim: &SmolStr) -> bool {
        self.leaves_for(claim)
    }

    fn handed_over_mb(&self, slot: &DeviceSlot) -> u64 {
        self.handed_over_mb(slot)
    }
}

/// Daemon-wide shared state every supervisor borrows. Cloning it is cheap
/// (every field is `Arc`-backed). Outside-world capabilities live inside
/// `system` ([`ananke_system::SystemDeps`]); everything else is
/// daemon-internal state.
///
/// `config` is the live [`ConfigManager`](ananke_config::manager::ConfigManager),
/// not a frozen `Arc<EffectiveConfig>`. Every supervisor reads its current
/// `ServiceConfig` through it so that `PUT /api/config` edits (priority,
/// context, override_tensor, idle_timeout, etc.) take effect on the next
/// spawn or eviction check without requiring a daemon restart. The name
/// can't change under a supervisor, so it stays on `SupervisorInit`.
#[derive(Clone)]
pub struct SupervisorDeps {
    pub db: Database,
    pub batcher: BatcherHandle,
    pub snapshot: ananke_observation::SharedSnapshot,
    pub allocations: Arc<parking_lot::Mutex<ananke_allocator::AllocationTable>>,
    pub rolling: RollingTable,
    pub observation: ObservationTable,
    pub registry: SupervisorRegistry,
    pub config: Arc<ananke_config::manager::ConfigManager>,
    pub events: EventBus,
    pub system: ananke_system::SystemDeps,
    pub inflight: ananke_tracking::inflight::InflightTable,
    /// Global activity table. Exposed on `SupervisorDeps` so the eviction
    /// planner can rank peers by LRU when picking a minimum victim set.
    pub activity: ananke_tracking::activity::ActivityTable,
    /// Shared GGUF + estimator cache. The supervisor's spawn-time
    /// estimator run writes into this cache so the management
    /// `ServiceDetail` handler sees the same numbers without doing a
    /// second GGUF read.
    pub estimate_cache: EstimateCacheHandle,
    /// Bumped whenever any supervisor's mirrored state, run id, or pid
    /// changes. The run id and pid move without an event of their own.
    pub mirror_changed: ChangeSignal,
    /// Set once the daemon has been told to stop, which is before it asks any
    /// supervisor to. A child can be signalled along with the daemon and be
    /// gone by then.
    pub shutting_down: watch::Receiver<bool>,
}

/// Identity fields that don't change across a reload. Everything else a
/// supervisor needs about its service (priority, context, health paths,
/// etc.) is fetched live from [`SupervisorDeps::config`] so edits pushed
/// via `PUT /api/config` reach already-spawned supervisors.
#[derive(Debug, Clone)]
pub struct ServiceIdentity {
    /// Service name — the primary key for registry lookups, events, the
    /// allocation table, etc.
    pub name: smol_str::SmolStr,
}

impl ServiceIdentity {
    /// Derive an identity from a boot-time [`ServiceConfig`].
    pub fn from_service(svc: &ServiceConfig) -> Self {
        Self {
            name: svc.name.clone(),
        }
    }
}

/// Per-service initialisation for a single supervisor task.
pub struct SupervisorInit {
    pub identity: ServiceIdentity,
    pub allocation: Allocation,
    pub service_id: i64,
    pub last_activity: ananke_tracking::activity::ActivityStamp,
    pub inflight: Arc<InflightCounter>,
    /// Start in `Disabled { UserDisabled }` rather than `Idle`: the operator
    /// disabled the service in an earlier run and the database still holds
    /// the mark.
    pub disabled: bool,
}

/// Spawn a supervisor task. `boot_svc` seeds the `current_svc()` fallback
/// used when the service is briefly removed from live config during a
/// reload — the reconciler will shut the supervisor down shortly after,
/// but any interim lookup still returns a sensible value.
pub fn spawn_supervisor(
    init: SupervisorInit,
    boot_svc: ServiceConfig,
    deps: SupervisorDeps,
) -> SupervisorHandle {
    let (tx, rx) = mpsc::channel(SUPERVISOR_COMMAND_MAILBOX);
    let name = init.identity.name.clone();
    // Shared with `RunLoop`: the supervisor task writes through this cell,
    // every `SupervisorHandle::peek*` reads from it. No separate in-task
    // copy of the state lives alongside it — there is exactly one
    // `{state, run_id, pid}` tuple per supervisor.
    let mirror = Arc::new(SyncMutex::new(MirroredState::initial(init.disabled)));
    let join = tokio::spawn(run(init, boot_svc, deps, rx, mirror.clone()));
    SupervisorHandle {
        name,
        tx,
        join: tokio::sync::Mutex::new(Some(join)),
        mirror,
        drains: Arc::default(),
        handed_over: SyncMutex::default(),
    }
}

/// `PersistFailed` reason when the supervisor task is gone before it acks an
/// enable or disable.
const SUPERVISOR_STOPPED: &str = "the service's supervisor has stopped";

/// Mailbox depth for per-supervisor command channels.
const SUPERVISOR_COMMAND_MAILBOX: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_service_is_draining_from_the_request_until_the_acknowledgement() {
        let (handle, mut mailbox) = SupervisorHandle::stub_with_mailbox();
        let handle = Arc::new(handle);
        assert!(!handle.is_draining());

        let drain = tokio::spawn({
            let handle = handle.clone();
            async move {
                handle
                    .begin_drain(crate::drain::DrainReason::Eviction)
                    .await
            }
        });
        let Some(SupervisorCommand::BeginDrain { ack, .. }) = mailbox.recv().await else {
            panic!("expected a drain");
        };
        // The task has not acted on the command, so the state is unchanged.
        assert_eq!(handle.peek_state(), ServiceState::Idle);
        assert!(handle.is_draining());

        ack.send(()).unwrap();
        drain.await.unwrap();
        assert!(!handle.is_draining());
    }
}
