//! Linux-only: reads `/proc/{pid}/cmdline` (through [`ProcFs`]). Reports the
//! workloads left behind when a data directory is copied or moved.
//!
//! Opening the database mints a new identity for such a directory, drops the
//! records it carried, and logs that it did. From then on nothing in ananke
//! will clean those workloads up. After a copy that is the point, because
//! another daemon is running them. After a move they are leaks, and only the
//! operator knows which it was. So this looks and reports, and never stops or
//! removes anything.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use ananke_db::Relocation;
use ananke_spawn::ContainerRuntime;
use ananke_system::{ProcFs, container::ContainerEngine};
use tracing::{info, warn};

use crate::orphans::{OWNER_LABEL, runtimes_named};

/// A container still labelled with the previous identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftBehindContainer {
    pub runtime: String,
    pub name: String,
    pub state: String,
}

/// A native process the previous installation recorded, still running.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftBehindProcess {
    pub pid: i32,
    pub command_line: String,
}

/// A runtime that could not be asked, so its containers are unknown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnansweredRuntime {
    pub runtime: String,
    pub error: String,
}

#[derive(Debug, Default)]
pub struct LeftBehind {
    pub containers: Vec<LeftBehindContainer>,
    pub processes: Vec<LeftBehindProcess>,
    pub unanswered: Vec<UnansweredRuntime>,
}

/// Find what still runs under the previous identity.
///
/// `configured` names the runtimes the current config uses. The records alone
/// are not enough: a copy taken while nothing was running has none, and the
/// original may have started containers since. When neither names a runtime,
/// Docker is tried in case the config once did, and its absence is not worth
/// reporting.
pub async fn survey(
    relocation: &Relocation,
    configured: &BTreeSet<String>,
    proc: &dyn ProcFs,
    engine: &dyn ContainerEngine,
) -> LeftBehind {
    let mut out = LeftBehind::default();

    let mut runtimes = runtimes_named(&relocation.running, &relocation.intents);
    runtimes.extend(configured.iter().cloned());
    let guessed = runtimes.is_empty();
    if guessed {
        runtimes.insert(ContainerRuntime::Docker.executable().to_string());
    }
    let filters = [format!("label={OWNER_LABEL}={}", relocation.previous_owner)];
    // Keyed by id, because two of the binaries may drive the same runtime.
    let mut containers = BTreeMap::new();
    for runtime in runtimes {
        let engine = engine.for_executable(&runtime);
        let error = match tokio::time::timeout(LIST_BOUND, engine.list(&filters)).await {
            Ok(Ok(found)) => {
                for c in found {
                    containers.entry(c.id).or_insert(LeftBehindContainer {
                        runtime: runtime.clone(),
                        name: c.name,
                        state: c.state,
                    });
                }
                continue;
            }
            Ok(Err(e)) if guessed && e.is_executable_missing() => continue,
            Ok(Err(e)) => e.to_string(),
            Err(_) => format!("no answer within {}s", LIST_BOUND.as_secs()),
        };
        out.unanswered.push(UnansweredRuntime { runtime, error });
    }
    out.containers = containers.into_values().collect();

    for row in &relocation.running {
        // A pid that now runs something else has been reused.
        if let Some(pid) = row.pid.and_then(|pid| i32::try_from(pid).ok())
            && proc.cmdline(pid).as_deref() == Some(row.command_line.as_str())
        {
            out.processes.push(LeftBehindProcess {
                pid,
                command_line: row.command_line.clone(),
            });
        }
    }
    out
}

/// Log everything [`survey`] found.
pub fn report(relocation: &Relocation, left: &LeftBehind) {
    for c in &left.containers {
        warn!(
            runtime = %c.runtime,
            container = %c.name,
            state = %c.state,
            "container carries the previous identity; if no daemon runs from the previous directory, remove it with `{} rm -f {}`",
            c.runtime,
            c.name
        );
    }
    for p in &left.processes {
        warn!(
            pid = p.pid,
            command = %p.command_line,
            "process was started from the previous directory; if no daemon runs from there, stop it by hand"
        );
    }
    for r in &left.unanswered {
        warn!(
            runtime = %r.runtime,
            error = %r.error,
            "cannot list containers carrying the previous identity; check with `{} ps -a --filter label={OWNER_LABEL}={}`",
            r.runtime,
            relocation.previous_owner
        );
    }
    if left.containers.is_empty() && left.processes.is_empty() && left.unanswered.is_empty() {
        info!("nothing started from the previous directory is still running");
    }
}

/// Cap on each listing, so that a runtime that hangs delays a report rather
/// than blocking startup.
const LIST_BOUND: Duration = Duration::from_secs(15);
