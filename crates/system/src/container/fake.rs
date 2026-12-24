//! In-memory container engine for deterministic tests. Records each
//! create/start/wait/TERM/KILL/remove operation so tests can assert on
//! operation ordering and script outcomes without invoking Docker or Podman.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicU32},
};

use ananke_errors::ExpectedError;
use ananke_spawn::ContainerSpec;
use async_trait::async_trait;
use parking_lot::Mutex;
use tokio::sync::Notify;

use crate::container::{
    PreparedContainer,
    types::{ContainerEngine, ContainerInspect, ContainerSummary, DynAsyncRead, ManagedContainer},
};

/// Externally-visible state of a fake container. Tests snapshot the vector
/// returned by [`FakeContainerEngine::snapshot`] and assert on transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FakeContainerState {
    /// Container created but not started.
    Created,
    /// Container started and running.
    Running,
    /// Container terminated via SIGTERM.
    Terminated,
    /// Container killed via SIGKILL.
    Killed,
    /// Container removed.
    Removed,
    /// Test-injected exit code.
    Exited { code: i32 },
}

/// Externally-visible snapshot of a fake container.
#[derive(Debug, Clone)]
pub struct FakeContainerSnapshot {
    pub id: String,
    pub name: String,
    pub image: String,
    pub command: Vec<String>,
    pub state: FakeContainerState,
    /// Records every lifecycle operation in order.
    pub operations: Vec<String>,
    pub exit_code: Option<i32>,
}

struct Inner {
    next_id: AtomicU32,
    slots: Vec<Slot>,
    /// Scripted outcomes for `create`: entries are consumed in order, `None`
    /// means succeed.
    create_outcomes: Vec<Option<String>>,
    /// Scripted outcomes for `start`.
    start_outcomes: Vec<bool>,
    /// Scripted outcomes for `wait`: `Some(code)` means exit, `None` means block.
    wait_outcomes: Vec<Option<i32>>,
    /// Scripted outcomes for TERM.
    term_outcomes: Vec<bool>,
    /// Scripted outcomes for KILL.
    kill_outcomes: Vec<bool>,
    /// Scripted outcomes for remove.
    remove_outcomes: Vec<bool>,
    /// When set, every query fails as though the runtime were not running.
    unreachable: bool,
    /// When set, every query fails as though the binary were not installed.
    not_installed: bool,
    /// What `wait` does once its scripted outcomes run out.
    unscripted_wait: UnscriptedWait,
    /// Every executable an engine handle was requested for, in order.
    requested_executables: Vec<String>,
    listed_under: Vec<Option<String>>,
}

/// See [`Inner::unscripted_wait`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum UnscriptedWait {
    /// The container exits with 0 at once.
    ExitZero,
    /// The container runs until something stops it.
    Run,
    /// The runtime cannot say whether the container is still running.
    Unanswered,
}

struct Slot {
    id: String,
    name: String,
    image: String,
    command: Vec<String>,
    labels: BTreeMap<String, String>,
    state: FakeContainerState,
    operations: Vec<String>,
    exit_code: Option<i32>,
    host_pid: Option<u32>,
}

impl Slot {
    fn snapshot(&self) -> FakeContainerSnapshot {
        FakeContainerSnapshot {
            id: self.id.clone(),
            name: self.name.clone(),
            image: self.image.clone(),
            command: self.command.clone(),
            state: self.state.clone(),
            operations: self.operations.clone(),
            exit_code: self.exit_code,
        }
    }
}

/// In-memory container engine. Every `create` records a new slot; tests
/// inspect state via [`snapshot`].
pub struct FakeContainerEngine {
    inner: Arc<Mutex<Inner>>,
    /// The executable this handle was resolved for, if any. Handles share
    /// one state — the fake models a single runtime — but each records the
    /// binary its own queries would have run.
    executable: Option<String>,
    /// Woken whenever a container's exit code is set. A blocked `wait` parks
    /// on this rather than polling: a spin loop keeps the runtime busy, which
    /// stops `start_paused` tests from ever advancing their timers.
    exited: Arc<Notify>,
}

impl FakeContainerEngine {
    pub fn new() -> Self {
        Self {
            exited: Arc::new(Notify::new()),
            executable: None,
            inner: Arc::new(Mutex::new(Inner {
                next_id: AtomicU32::new(1),
                slots: Vec::new(),
                create_outcomes: Vec::new(),
                start_outcomes: Vec::new(),
                wait_outcomes: Vec::new(),
                term_outcomes: Vec::new(),
                kill_outcomes: Vec::new(),
                remove_outcomes: Vec::new(),
                unreachable: false,
                not_installed: false,
                unscripted_wait: UnscriptedWait::ExitZero,
                requested_executables: Vec::new(),
                listed_under: Vec::new(),
            })),
        }
    }

    /// Snapshot every container this engine has created, in order.
    pub fn snapshot(&self) -> Vec<FakeContainerSnapshot> {
        self.inner
            .lock()
            .slots
            .iter()
            .map(|s| s.snapshot())
            .collect()
    }

    /// Find a slot by ID.
    pub fn find(&self, id: &str) -> Option<FakeContainerSnapshot> {
        self.snapshot().into_iter().find(|c| c.id == id)
    }

    /// Script the next `create` to fail with the given error string.
    pub fn fail_create(&self, error: &str) {
        self.inner.lock().create_outcomes.push(Some(error.into()));
    }

    /// Set create to succeed.
    pub fn succeed_create(&self) {
        self.inner.lock().create_outcomes.push(None);
    }

    /// Script the next `start` to fail or succeed.
    pub fn fail_start(&self) {
        self.inner.lock().start_outcomes.push(false);
    }

    pub fn succeed_start(&self) {
        self.inner.lock().start_outcomes.push(true);
    }

    /// Script the next `wait` to return the given exit code, or `None` to block.
    pub fn wait_exit(&self, code: i32) {
        self.inner.lock().wait_outcomes.push(Some(code));
    }

    pub fn wait_block(&self) {
        self.inner.lock().wait_outcomes.push(None);
    }

    /// Let containers run until something stops them. For a test that runs a
    /// supervisor, which waits again after every event it handles and so uses
    /// up any number of scripted outcomes.
    pub fn run_until_stopped(&self) {
        self.inner.lock().unscripted_wait = UnscriptedWait::Run;
    }

    /// Fail every `wait` from now on, including those under way, as though the
    /// runtime stopped answering. The containers keep running.
    pub fn stop_answering_waits(&self) {
        self.inner.lock().unscripted_wait = UnscriptedWait::Unanswered;
        self.exited.notify_waiters();
    }

    /// Script the next `remove` to fail, so a test can exercise the
    /// reconciliation block that failed cleanup is supposed to leave behind.
    pub fn fail_remove(&self) {
        self.inner.lock().remove_outcomes.push(false);
    }

    pub fn succeed_remove(&self) {
        self.inner.lock().remove_outcomes.push(true);
    }

    /// Make every query fail as though the runtime were unavailable. This
    /// is the case a fake that only models success cannot express, and the
    /// one where mistaking "cannot ask" for "not there" destroys records.
    pub fn set_unreachable(&self, unreachable: bool) {
        self.inner.lock().unreachable = unreachable;
    }

    /// Make every query fail as though the runtime's binary were not on the
    /// machine at all.
    pub fn set_not_installed(&self, not_installed: bool) {
        self.inner.lock().not_installed = not_installed;
    }

    /// The error a query fails with, if one was asked for.
    fn query_error(&self) -> Option<ExpectedError> {
        let inner = self.inner.lock();
        if inner.not_installed {
            let executable = self.executable.clone().unwrap_or_else(|| "docker".into());
            return Some(ExpectedError::executable_missing(executable));
        }
        inner.unreachable.then(|| {
            ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "cannot connect to the container runtime".to_string(),
            )
        })
    }

    /// Executables an engine handle was requested for, in order. Lets a
    /// test assert that a container is driven by the binary its record
    /// names rather than by whichever the process happens to default to.
    pub fn requested_executables(&self) -> Vec<String> {
        self.inner.lock().requested_executables.clone()
    }

    /// The executable each `list` ran under, in order. `None` is the
    /// process default. Lets a test assert which runtimes a scan reached.
    pub fn listed_under(&self) -> Vec<Option<String>> {
        self.inner.lock().listed_under.clone()
    }

    /// Force a container to exit with a code.
    pub fn exit(&self, id: &str, code: i32) -> bool {
        let mut inner = self.inner.lock();
        let Some(slot) = inner.slots.iter_mut().find(|s| s.id == id) else {
            return false;
        };
        if matches!(slot.state, FakeContainerState::Running) {
            slot.state = FakeContainerState::Exited { code };
            slot.exit_code = Some(code);
            drop(inner);
            self.exited.notify_waiters();
            true
        } else {
            false
        }
    }
}

impl Default for FakeContainerEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ContainerEngine for FakeContainerEngine {
    /// One fake engine backs every runtime: tests script outcomes on the
    /// shared state rather than per binary.
    fn for_executable(&self, executable: &str) -> Arc<dyn ContainerEngine> {
        // Recorded so a test can tell which binary a caller resolved. The
        // handle still shares one state: the fake models a single runtime.
        self.inner
            .lock()
            .requested_executables
            .push(executable.to_string());
        Arc::new(Self {
            executable: Some(executable.to_string()),
            ..self.clone()
        })
    }

    async fn create(&self, spec: &ContainerSpec) -> Result<PreparedContainer, ExpectedError> {
        let outcome = {
            let mut inner = self.inner.lock();
            let outcome = inner.create_outcomes.pop();
            inner
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            outcome
        };
        if let Some(Some(err)) = outcome {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                err,
            ));
        }
        let id = {
            let mut inner = self.inner.lock();
            let n = inner
                .next_id
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let id = format!("fake{n:04x}");
            inner.slots.push(Slot {
                id: id.clone(),
                name: spec.name.clone(),
                image: spec.image.clone(),
                command: spec.command.clone(),
                labels: spec.labels.clone(),
                state: FakeContainerState::Created,
                operations: vec!["create".into()],
                exit_code: None,
                host_pid: None,
            });
            id
        };
        Ok(PreparedContainer {
            id,
            name: spec.name.clone(),
            runtime_executable: spec
                .runtime_executable
                .clone()
                .unwrap_or_else(|| spec.runtime.executable().into()),
            runtime: spec.runtime,
            engine: std::sync::Arc::new(self.clone()),
        })
    }

    async fn start(
        &self,
        prepared: &PreparedContainer,
    ) -> Result<Box<dyn ManagedContainer>, ExpectedError> {
        let should_succeed = {
            let mut inner = self.inner.lock();
            let outcome = inner.start_outcomes.pop().unwrap_or(true);
            if outcome {
                let Some(slot) = inner.slots.iter_mut().find(|s| s.id == prepared.id) else {
                    return Err(ExpectedError::config_unparseable(
                        std::path::PathBuf::from("<fake>"),
                        "start: unknown container id".to_string(),
                    ));
                };
                slot.state = FakeContainerState::Running;
                slot.operations.push("start".into());
                slot.host_pid = Some(3000 + prepared.id.len() as u32);
            }
            outcome
        };
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "start failed".to_string(),
            ));
        }
        let host_pid = {
            let inner = self.inner.lock();
            inner
                .slots
                .iter()
                .find(|s| s.id == prepared.id)
                .and_then(|s| s.host_pid)
        };
        Ok(Box::new(FakeRunningContainer {
            engine: self.clone(),
            id: prepared.id.clone(),
            name: prepared.name.clone(),
            runtime_executable: prepared.runtime_executable.clone(),
            host_pid,
        }))
    }

    async fn remove_prepared(&self, prepared: &PreparedContainer) -> Result<(), ExpectedError> {
        let should_succeed = {
            let mut inner = self.inner.lock();
            let outcome = inner.remove_outcomes.pop().unwrap_or(true);
            if outcome && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == prepared.id) {
                slot.state = FakeContainerState::Removed;
                slot.operations.push("remove".into());
            }
            outcome
        };
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "remove failed".to_string(),
            ));
        }
        Ok(())
    }

    async fn inspect(&self, id: &str) -> Result<Option<ContainerInspect>, ExpectedError> {
        if let Some(error) = self.query_error() {
            return Err(error);
        }
        let inner = self.inner.lock();
        let slot = inner
            .slots
            .iter()
            .find(|s| s.id == id)
            .filter(|s| s.state != FakeContainerState::Removed);
        let Some(slot) = slot else {
            return Ok(None);
        };
        let (state_str, exit_code) = match &slot.state {
            FakeContainerState::Created => ("created".into(), None),
            FakeContainerState::Running => ("running".into(), None),
            FakeContainerState::Terminated => ("exited".into(), Some(0)),
            FakeContainerState::Killed => ("exited".into(), Some(137)),
            FakeContainerState::Removed => ("removed".into(), None),
            FakeContainerState::Exited { code } => ("exited".into(), Some(*code)),
        };
        Ok(Some(ContainerInspect {
            id: slot.id.clone(),
            name: slot.name.clone(),
            state: state_str,
            exit_code,
            host_pid: slot.host_pid,
            owner: slot
                .labels
                .get(crate::container::render::OWNER_LABEL)
                .cloned(),
        }))
    }

    async fn remove(&self, id: &str) -> Result<(), ExpectedError> {
        let should_succeed = {
            let mut inner = self.inner.lock();
            let outcome = inner.remove_outcomes.pop().unwrap_or(true);
            if outcome && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == id) {
                slot.state = FakeContainerState::Removed;
                slot.operations.push("remove".into());
            }
            outcome
        };
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "remove failed".to_string(),
            ));
        }
        Ok(())
    }

    async fn list(&self, filters: &[String]) -> Result<Vec<ContainerSummary>, ExpectedError> {
        self.inner.lock().listed_under.push(self.executable.clone());
        if let Some(error) = self.query_error() {
            return Err(error);
        }
        let inner = self.inner.lock();
        let mut out = Vec::new();
        for slot in &inner.slots {
            if slot.state == FakeContainerState::Removed {
                continue;
            }
            // Honour `label=key=value` filters. Reconciliation scopes its
            // lookups by the owner label, and a fake that ignored filters
            // would let that scoping silently regress.
            if !filters.iter().all(|f| slot_matches_filter(slot, f)) {
                continue;
            }
            let (state_str, _) = match &slot.state {
                FakeContainerState::Created => ("created".into(), None),
                FakeContainerState::Running => ("running".into(), None),
                FakeContainerState::Terminated => ("exited".into(), Some(0)),
                FakeContainerState::Killed => ("exited".into(), Some(137)),
                FakeContainerState::Removed => ("removed".into(), None),
                FakeContainerState::Exited { code } => ("exited".into(), Some(*code)),
            };
            out.push(ContainerSummary {
                id: slot.id.clone(),
                name: slot.name.clone(),
                state: state_str,
                owner: slot
                    .labels
                    .get(crate::container::render::OWNER_LABEL)
                    .cloned(),
            });
        }
        Ok(out)
    }
}

impl Clone for FakeContainerEngine {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            exited: Arc::clone(&self.exited),
            executable: self.executable.clone(),
        }
    }
}

/// Whether a slot satisfies one `--filter` expression. Only `label=k=v` is
/// understood; any other expression matches everything, mirroring the fact
/// that reconciliation only ever filters by label.
fn slot_matches_filter(slot: &Slot, filter: &str) -> bool {
    let Some(expr) = filter.strip_prefix("label=") else {
        return true;
    };
    match expr.split_once('=') {
        Some((key, value)) => slot.labels.get(key).map(String::as_str) == Some(value),
        None => slot.labels.contains_key(expr),
    }
}

/// Fake running-container handle.
pub struct FakeRunningContainer {
    engine: FakeContainerEngine,
    id: String,
    name: String,
    runtime_executable: String,
    host_pid: Option<u32>,
}

#[async_trait]
impl ManagedContainer for FakeRunningContainer {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn runtime_executable(&self) -> &str {
        &self.runtime_executable
    }

    fn host_pid(&self) -> Option<u32> {
        self.host_pid
    }

    fn logs(&self) -> Vec<DynAsyncRead> {
        vec![Box::pin(tokio::io::empty())]
    }

    async fn wait(&self) -> Result<i32, ExpectedError> {
        let outcome = {
            let mut inner = self.engine.inner.lock();
            let unscripted = match inner.unscripted_wait {
                UnscriptedWait::ExitZero => Some(0),
                UnscriptedWait::Run | UnscriptedWait::Unanswered => None,
            };
            let outcome = inner.wait_outcomes.pop().unwrap_or(unscripted);
            if let Some(code) = outcome
                && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == self.id)
            {
                slot.state = FakeContainerState::Exited { code };
                slot.operations.push("wait".into());
                slot.exit_code = Some(code);
            }
            outcome
        };
        match outcome {
            Some(code) => Ok(code),
            None => {
                // Block until something sets an exit code — `exit`, or a
                // KILL. Parking on the notify (rather than polling) leaves
                // the runtime idle, which is what lets a `start_paused` test
                // advance to its drain deadline.
                loop {
                    let waiter = self.engine.exited.notified();
                    {
                        let inner = self.engine.inner.lock();
                        if let Some(slot) = inner.slots.iter().find(|s| s.id == self.id)
                            && let Some(code) = slot.exit_code
                        {
                            return Ok(code);
                        }
                        if inner.unscripted_wait == UnscriptedWait::Unanswered {
                            return Err(ExpectedError::config_unparseable(
                                std::path::PathBuf::from("<fake>"),
                                "cannot connect to the container runtime".to_string(),
                            ));
                        }
                    }
                    waiter.await;
                }
            }
        }
    }

    async fn terminate(&self) -> Result<(), ExpectedError> {
        let should_succeed = {
            let mut inner = self.engine.inner.lock();
            let outcome = inner.term_outcomes.pop().unwrap_or(true);
            if outcome && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == self.id) {
                slot.state = FakeContainerState::Terminated;
                slot.operations.push("terminate".into());
            }
            outcome
        };
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "terminate failed".to_string(),
            ));
        }
        Ok(())
    }

    async fn kill(&self) -> Result<(), ExpectedError> {
        let should_succeed = {
            let mut inner = self.engine.inner.lock();
            let outcome = inner.kill_outcomes.pop().unwrap_or(true);
            if outcome && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == self.id) {
                slot.state = FakeContainerState::Killed;
                slot.operations.push("kill".into());
                // A killed container exits; SIGKILL is 9, so 137 the way
                // both runtimes report it.
                slot.exit_code = Some(137);
            }
            outcome
        };
        self.engine.exited.notify_waiters();
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "kill failed".to_string(),
            ));
        }
        Ok(())
    }

    async fn remove(&self) -> Result<(), ExpectedError> {
        let should_succeed = {
            let mut inner = self.engine.inner.lock();
            let outcome = inner.remove_outcomes.pop().unwrap_or(true);
            if outcome && let Some(slot) = inner.slots.iter_mut().find(|s| s.id == self.id) {
                slot.state = FakeContainerState::Removed;
                slot.operations.push("remove".into());
            }
            outcome
        };
        if !should_succeed {
            return Err(ExpectedError::config_unparseable(
                std::path::PathBuf::from("<fake>"),
                "remove failed".to_string(),
            ));
        }
        Ok(())
    }
}
