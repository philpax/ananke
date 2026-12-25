//! Process spawn + lifecycle abstraction.
//!
//! The supervisor state machine never touches `tokio::process` or `nix`
//! directly. Instead it calls methods on a [`ProcessSpawner`] (to start a
//! new child) and on the returned [`ManagedChild`] (to read stdout/stderr,
//! wait for exit, or terminate). Two implementations live here:
//!
//! - [`LocalSpawner`]: wraps `tokio::process::Command` + `nix::sys::signal`
//!   for real children. Used by the daemon in production.
//! - [`FakeSpawner`]: produces purely in-memory [`FakeChild`] handles with
//!   virtual pids, no OS processes. Exported under the `test-fakes` feature
//!   so integration tests can assert "service X's child was terminated"
//!   without probing real pids or sleeping.
//!
//! This boundary is the single place in the crate that owns the child
//! process model. Keeping it here means a scheduler regression test can
//! observe the effects of a config reload on process state without waiting
//! on wall-clock or racing with OS cleanup.

use std::{collections::BTreeMap, ffi::OsString, io, pin::Pin, process::ExitStatus};

use ananke_errors::ExpectedError;
use ananke_spawn::SpawnConfig;
use async_trait::async_trait;
#[cfg(any(test, feature = "test-fakes"))]
pub use fake::{FakeChildSnapshot, FakeProcessState, FakeSpawner};
use tokio::io::AsyncRead;

/// Owned reader for a child's stdout or stderr.
///
/// Boxed trait object so production can hand out `tokio::process::ChildStdout`
/// and tests can substitute `tokio::io::empty()` without changing the consumer
/// signature. The log-pump code adds its own `BufReader` on top.
pub type DynAsyncRead = Pin<Box<dyn AsyncRead + Send + Unpin + 'static>>;

/// Spawn a child process described by [`SpawnConfig`]. Implementations are
/// expected to be cheap to clone (everything is `Arc`-backed or unit-sized)
/// and thread-safe — the daemon stores a single `Arc<dyn ProcessSpawner>`
/// inside `SupervisorDeps` and every supervisor borrows it.
#[async_trait]
pub trait ProcessSpawner: Send + Sync + 'static {
    async fn spawn(&self, cfg: &SpawnConfig) -> Result<Box<dyn ManagedChild>, ExpectedError>;
}

/// Handle to a running child process. Dropped handles are expected to
/// release OS resources; [`LocalChild`] achieves this via
/// `Command::kill_on_drop`.
#[async_trait]
pub trait ManagedChild: Send + 'static {
    /// Process identifier — an OS pid for the real impl, a virtual counter
    /// for the fake. `None` only if the child has already been reaped.
    fn id(&self) -> Option<u32>;

    /// Take ownership of the child's stdout reader, if not already consumed.
    fn take_stdout(&mut self) -> Option<DynAsyncRead>;

    /// Take ownership of the child's stderr reader.
    fn take_stderr(&mut self) -> Option<DynAsyncRead>;

    /// Await the child's exit.
    async fn wait(&mut self) -> io::Result<ExitStatus>;

    /// Request graceful termination (SIGTERM on Unix). Does not block on
    /// the child actually exiting — callers that need confirmation should
    /// combine with [`wait`](Self::wait) under a timeout.
    async fn sigterm(&mut self) -> io::Result<()>;

    /// Force-kill (SIGKILL on Unix). Idempotent.
    async fn sigkill(&mut self) -> io::Result<()>;
}

// ---------------------------------------------------------------------------
// Production impl: tokio::process + nix signals.
// ---------------------------------------------------------------------------

use nix::{
    sys::{prctl, signal::Signal as NixSignal},
    unistd::Pid,
};
use tokio::process::{ChildStderr, ChildStdout, Command};

/// Spawn real children via `tokio::process`. Sets `PR_SET_PDEATHSIG =
/// SIGTERM` in the child so a daemon crash takes its kids with it.
///
/// Captures the daemon's environment at construction so child processes
/// can inherit it (when `SpawnConfig::env_inherit` is `true`).
pub struct LocalSpawner {
    inherited: BTreeMap<String, String>,
}

impl LocalSpawner {
    pub fn new() -> Self {
        Self {
            inherited: std::env::vars().collect(),
        }
    }
}

impl Default for LocalSpawner {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ProcessSpawner for LocalSpawner {
    async fn spawn(&self, cfg: &SpawnConfig) -> Result<Box<dyn ManagedChild>, ExpectedError> {
        let resolved = cfg.resolve_env(&self.inherited);
        let mut cmd = Command::new(&cfg.binary);
        cmd.args(cfg.args.iter().map(OsString::from));
        cmd.env_clear();
        for (k, v) in &resolved {
            cmd.env(k, v);
        }
        cmd.stdin(std::process::Stdio::null());
        cmd.stdout(std::process::Stdio::piped());
        cmd.stderr(std::process::Stdio::piped());
        cmd.kill_on_drop(true);
        // SAFETY: pre_exec runs in the child after fork, before exec. Only
        // async-signal-safe operations are permitted here; prctl(2) is
        // async-signal-safe on Linux.
        unsafe {
            cmd.pre_exec(|| {
                prctl::set_pdeathsig(NixSignal::SIGTERM).map_err(io::Error::other)?;
                Ok(())
            });
        }
        let mut inner = cmd.spawn().map_err(|e| {
            ExpectedError::config_unparseable(
                std::path::PathBuf::from("<spawn>"),
                format!("spawn {}: {e}", cfg.binary),
            )
        })?;
        let pid = inner.id();
        let stdout: Option<DynAsyncRead> = inner
            .stdout
            .take()
            .map(|s: ChildStdout| Box::pin(s) as DynAsyncRead);
        let stderr: Option<DynAsyncRead> = inner
            .stderr
            .take()
            .map(|s: ChildStderr| Box::pin(s) as DynAsyncRead);
        Ok(Box::new(LocalChild {
            inner,
            pid,
            stdout,
            stderr,
        }))
    }
}

struct LocalChild {
    inner: tokio::process::Child,
    pid: Option<u32>,
    stdout: Option<DynAsyncRead>,
    stderr: Option<DynAsyncRead>,
}

#[async_trait]
impl ManagedChild for LocalChild {
    fn id(&self) -> Option<u32> {
        self.pid
    }

    fn take_stdout(&mut self) -> Option<DynAsyncRead> {
        self.stdout.take()
    }

    fn take_stderr(&mut self) -> Option<DynAsyncRead> {
        self.stderr.take()
    }

    async fn wait(&mut self) -> io::Result<ExitStatus> {
        self.inner.wait().await
    }

    async fn sigterm(&mut self) -> io::Result<()> {
        let Some(pid) = self.pid else {
            return Ok(());
        };
        match nix::sys::signal::kill(Pid::from_raw(pid as i32), NixSignal::SIGTERM) {
            Ok(()) => Ok(()),
            // The child may already have exited; SIGTERM on a reaped pid is
            // a no-op, not an error.
            Err(nix::errno::Errno::ESRCH) => Ok(()),
            Err(e) => Err(io::Error::other(e)),
        }
    }

    async fn sigkill(&mut self) -> io::Result<()> {
        self.inner.kill().await
    }
}

// ---------------------------------------------------------------------------
// Test impl: virtual children with no OS state.
// ---------------------------------------------------------------------------

#[cfg(any(test, feature = "test-fakes"))]
mod fake {
    use std::sync::Arc;

    use parking_lot::{Mutex, RwLock};
    use tokio::{io::AsyncWriteExt, sync::watch};

    use super::*;

    /// Externally-visible state of a fake child. Tests snapshot the vector
    /// returned by [`FakeSpawner::children`] and assert on transitions.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum FakeProcessState {
        /// The supervisor spawned this child and hasn't called terminate.
        Running,
        /// The supervisor called `sigterm`.
        SigTerm,
        /// The supervisor called `sigkill` (either directly or after SIGTERM).
        SigKill,
        /// A test helper forced this child to self-exit.
        SelfExited { code: i32 },
        /// A test helper killed this child from outside the supervisor.
        KilledOutside { signal: i32 },
    }

    #[derive(Debug, Clone)]
    pub struct FakeChildSnapshot {
        pub pid: u32,
        pub binary: String,
        pub args: Vec<String>,
        pub env: std::collections::BTreeMap<String, String>,
        pub state: FakeProcessState,
    }

    struct ChildSlot {
        pid: u32,
        binary: String,
        args: Vec<String>,
        env: std::collections::BTreeMap<String, String>,
        state: FakeProcessState,
        /// Published `true` exactly once when the child transitions out of
        /// `Running`. `watch` (rather than `oneshot`) so a supervisor that
        /// re-awaits `wait()` across `tokio::select!` cancellations doesn't
        /// observe a spurious "child exited" on the second call.
        exit_tx: watch::Sender<bool>,
    }

    struct Inner {
        next_pid: u32,
        slots: Vec<Arc<Mutex<ChildSlot>>>,
        ignore_sigterm: bool,
        last_words: String,
    }

    /// In-memory spawner. Every call to [`spawn`](ProcessSpawner::spawn)
    /// records a new child with a fresh virtual pid; tests inspect state
    /// via [`children`](Self::children).
    ///
    /// The spawner carries a settable *inherited* environment that
    /// [`SpawnConfig::resolve_env`] layers per-service `env` overrides on
    /// top of. Defaults to empty, so a test that only asserts on
    /// `CUDA_VISIBLE_DEVICES` sees nothing else. Integration tests
    /// inject a controlled inherited env via [`set_inherited_env`] to
    /// verify end-to-end env propagation.
    pub struct FakeSpawner {
        inner: Arc<Mutex<Inner>>,
        inherited: Arc<RwLock<BTreeMap<String, String>>>,
    }

    impl FakeSpawner {
        pub fn new() -> Self {
            Self {
                inner: Arc::new(Mutex::new(Inner {
                    next_pid: 1000,
                    slots: Vec::new(),
                    ignore_sigterm: false,
                    last_words: String::new(),
                })),
                inherited: Arc::new(RwLock::new(BTreeMap::new())),
            }
        }

        /// Construct with a pre-populated inherited environment.
        pub fn with_inherited_env(env: BTreeMap<String, String>) -> Self {
            let me = Self::new();
            *me.inherited.write() = env;
            me
        }

        /// Set the inherited environment after construction. Safe to call
        /// before any service is `ensure()`d — the env is read at spawn
        /// time, not at construction.
        pub fn set_inherited_env(&self, env: BTreeMap<String, String>) {
            *self.inherited.write() = env;
        }

        /// Variant whose children silently drop SIGTERM — used to exercise
        /// the SIGTERM→SIGKILL escalation in the drain pipeline without
        /// spawning real processes with `trap '' TERM`.
        pub fn ignoring_sigterm() -> Self {
            let me = Self::new();
            me.set_ignore_sigterm(true);
            me
        }

        /// Choose whether children spawned from now on drop SIGTERM, for a
        /// spawner a harness has already built.
        pub fn set_ignore_sigterm(&self, ignore: bool) {
            self.inner.lock().ignore_sigterm = ignore;
        }

        /// What each child spawned from now on writes to stderr once it has
        /// exited, as the last of a real one's output can arrive after its exit
        /// status does.
        pub fn set_last_words(&self, output: &str) {
            self.inner.lock().last_words = output.to_string();
        }

        /// Snapshot every child this spawner has ever produced, in order.
        pub fn children(&self) -> Vec<FakeChildSnapshot> {
            self.inner
                .lock()
                .slots
                .iter()
                .map(|slot| {
                    let s = slot.lock();
                    FakeChildSnapshot {
                        pid: s.pid,
                        binary: s.binary.clone(),
                        args: s.args.clone(),
                        env: s.env.clone(),
                        state: s.state.clone(),
                    }
                })
                .collect()
        }

        /// Resolve a child by its virtual pid. Returns `None` if no slot
        /// exists for `pid`.
        pub fn child(&self, pid: u32) -> Option<FakeChildSnapshot> {
            self.children().into_iter().find(|c| c.pid == pid)
        }

        /// Force the child with `pid` to self-exit. Tests use this to
        /// exercise the supervisor's "child exited unexpectedly" branches
        /// without any real process behaviour.
        pub fn exit(&self, pid: u32, code: i32) -> bool {
            self.end(pid, FakeProcessState::SelfExited { code })
        }

        /// Kill the child with `pid` the way the kernel's OOM killer would.
        pub fn kill_from_outside(&self, pid: u32, signal: i32) -> bool {
            self.end(pid, FakeProcessState::KilledOutside { signal })
        }

        fn end(&self, pid: u32, state: FakeProcessState) -> bool {
            let inner = self.inner.lock();
            let Some(slot) = inner.slots.iter().find(|s| s.lock().pid == pid) else {
                return false;
            };
            let mut s = slot.lock();
            if !matches!(s.state, FakeProcessState::Running) {
                return false;
            }
            s.state = state;
            let _ = s.exit_tx.send(true);
            true
        }
    }

    impl Default for FakeSpawner {
        fn default() -> Self {
            Self::new()
        }
    }

    #[async_trait]
    impl ProcessSpawner for FakeSpawner {
        async fn spawn(&self, cfg: &SpawnConfig) -> Result<Box<dyn ManagedChild>, ExpectedError> {
            let resolved = cfg.resolve_env(&self.inherited.read());
            let (tx, rx) = watch::channel(false);
            let (slot, ignore_sigterm, last_words) = {
                let mut inner = self.inner.lock();
                let pid = inner.next_pid;
                inner.next_pid += 1;
                let slot = Arc::new(Mutex::new(ChildSlot {
                    pid,
                    binary: cfg.binary.clone(),
                    args: cfg.args.clone(),
                    env: resolved,
                    state: FakeProcessState::Running,
                    exit_tx: tx,
                }));
                inner.slots.push(slot.clone());
                (slot, inner.ignore_sigterm, inner.last_words.clone())
            };
            let stderr: DynAsyncRead = if last_words.is_empty() {
                Box::pin(tokio::io::empty())
            } else {
                let (mut writer, reader) = tokio::io::duplex(1024);
                let mut exited = rx.clone();
                tokio::spawn(async move {
                    let _ = exited.wait_for(|v| *v).await;
                    tokio::time::sleep(LAST_WORDS_DELAY).await;
                    let _ = writer.write_all(last_words.as_bytes()).await;
                });
                Box::pin(reader)
            };
            Ok(Box::new(FakeChild {
                slot,
                exit_rx: rx,
                stdout: Some(Box::pin(tokio::io::empty()) as DynAsyncRead),
                stderr: Some(stderr),
                ignore_sigterm,
            }))
        }
    }

    struct FakeChild {
        slot: Arc<Mutex<ChildSlot>>,
        exit_rx: watch::Receiver<bool>,
        stdout: Option<DynAsyncRead>,
        stderr: Option<DynAsyncRead>,
        ignore_sigterm: bool,
    }

    #[async_trait]
    impl ManagedChild for FakeChild {
        fn id(&self) -> Option<u32> {
            Some(self.slot.lock().pid)
        }

        fn take_stdout(&mut self) -> Option<DynAsyncRead> {
            self.stdout.take()
        }

        fn take_stderr(&mut self) -> Option<DynAsyncRead> {
            self.stderr.take()
        }

        async fn wait(&mut self) -> io::Result<ExitStatus> {
            // Wait until the sender publishes `true`. Safe to re-await
            // across `tokio::select!` cancellations: the watch receiver
            // is not consumed, so a second call blocks if the first was
            // dropped before the child actually exited.
            let _ = self.exit_rx.wait_for(|v| *v).await;
            Ok(exit_status(&self.slot.lock().state))
        }

        async fn sigterm(&mut self) -> io::Result<()> {
            if !self.ignore_sigterm {
                self.terminate(FakeProcessState::SigTerm);
            }
            Ok(())
        }

        async fn sigkill(&mut self) -> io::Result<()> {
            self.terminate(FakeProcessState::SigKill);
            Ok(())
        }
    }

    impl FakeChild {
        fn terminate(&self, new_state: FakeProcessState) {
            let mut slot = self.slot.lock();
            if !matches!(slot.state, FakeProcessState::Running) {
                return;
            }
            slot.state = new_state;
            let _ = slot.exit_tx.send(true);
        }
    }

    impl Drop for FakeChild {
        fn drop(&mut self) {
            // Mirror tokio's `kill_on_drop`: if the supervisor drops the
            // handle without explicit termination (e.g. a panic unwound
            // through its own state machine), pretend the OS killed it.
            let mut slot = self.slot.lock();
            if matches!(slot.state, FakeProcessState::Running) {
                slot.state = FakeProcessState::SigKill;
                let _ = slot.exit_tx.send(true);
            }
        }
    }

    /// The status a child reports. `ExitStatus` has no stable public
    /// constructor; `ExitStatusExt` (Unix) takes the raw wait status. One the
    /// supervisor stopped counts as having exited cleanly.
    fn exit_status(state: &FakeProcessState) -> ExitStatus {
        use std::os::unix::process::ExitStatusExt;
        ExitStatus::from_raw(match state {
            FakeProcessState::SelfExited { code } => (code & 0xff) << 8,
            FakeProcessState::KilledOutside { signal } => *signal,
            FakeProcessState::Running | FakeProcessState::SigTerm | FakeProcessState::SigKill => 0,
        })
    }

    /// How long after a child's exit its last words arrive.
    const LAST_WORDS_DELAY: std::time::Duration = std::time::Duration::from_millis(50);
}
