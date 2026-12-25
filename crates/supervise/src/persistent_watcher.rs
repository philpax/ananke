//! Background loop that brings persistent services back after they were
//! unloaded.
//!
//! A persistent service auto-respawns when VRAM permits — the corollary
//! of making persistent services evictable while idle. The cheapest
//! implementation is a short poll: tick every
//! `TICK` seconds, snapshot each persistent supervisor, and fire
//! `ensure()` on anything dormant. If the ensure finds no capacity, the
//! service stays where it was and we try again on the next tick — no
//! special-case needed for "wait until VRAM frees".
//!
//! An ensure from here evicts another persistent service only at a strictly
//! lower priority. Of two that do not fit together, the one that is up
//! stays up.
//!
//! It keeps out of the way of on-demand services. While one holds memory, and
//! for `daemon.persistent_return_delay` after the last one has given it up,
//! nothing is brought back: whoever was using that model may well return to it,
//! and should not find its memory taken. A start holds its memory from the moment
//! it claims it, which can be minutes before it is loaded, if a service that it
//! displaces has requests to finish. A service that a config reload removes holds
//! it until it has stopped.
//!
//! Only this loop waits. The start at boot or on a config reload, a request, and
//! an operator's start do not go through it. Nor does it call off a start of its
//! own that is evicting when an on-demand service comes along: that would leave
//! the evicted service stopped for nothing.
//!
//! The tick is deliberately slower than the supervisor command
//! channel is fast, so we don't meaningfully load the registry.
//! `ensure()` is idempotent once a service is already
//! Starting/Running, so racing it against a user-driven
//! `/v1/chat/completions` causes no harm.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use ananke_allocator::AllocationTable;
use ananke_api::{events::Event, services::detail::ReturnWait};
use ananke_config::{EffectiveConfig, Lifecycle, manager::ConfigManager};
use ananke_events::EventBus;
use parking_lot::Mutex;
use smol_str::SmolStr;
use tokio::{
    sync::{broadcast::error::RecvError, watch},
    time::Instant,
};
use tracing::debug;

use crate::{handle::SupervisorHandle, registry::SupervisorRegistry, state::ServiceState};

const TICK: Duration = Duration::from_secs(5);

/// Everything the persistent-service re-ensure loop needs from the daemon.
/// Kept as its own struct (rather than taking `AppState`) so supervise
/// never imports the daemon's composition root.
#[derive(Clone)]
pub struct PersistentWatchDeps {
    pub config: Arc<ConfigManager>,
    pub registry: SupervisorRegistry,
    pub allocations: Arc<Mutex<AllocationTable>>,
    pub events: EventBus,
    pub hold: ReturnHold,
}

/// What the loop waits for before it brings persistent services back, if it
/// does. The loop acts on this and the service detail shows it, so the two agree.
#[derive(Clone, Default)]
pub struct ReturnHold(Arc<Mutex<Option<ReturnWait>>>);

impl ReturnHold {
    pub fn get(&self) -> Option<ReturnWait> {
        *self.0.lock()
    }
}

pub async fn run_loop(deps: PersistentWatchDeps, mut shutdown: watch::Receiver<bool>) {
    let mut events = deps.events.subscribe();
    let mut lifecycles = Lifecycles::default();
    lifecycles.learn(&deps.config.effective());
    let mut pledged = Pledged::default();
    pledged.catch_up(&deps, &lifecycles);
    // When an on-demand service last gave up its memory. `None` until one has,
    // so that nothing waits after the daemon starts.
    let mut last_unload: Option<Unload> = None;
    let mut tick = tokio::time::interval(TICK);
    // Skip rather than burst on missed ticks: if a prior `tick.tick()`
    // was blocked (e.g. awaiting a peer snapshot that queued behind a
    // long drain), we don't want to fire N back-to-back re-ensures —
    // one catch-up is enough.
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    // Absorb the immediate tick so we pace from `TICK` onward; the
    // daemon's boot-time `provision::boot` already ensures every
    // persistent service once, and re-firing at t=0 would race with it.
    tick.tick().await;

    loop {
        tokio::select! {
            // An unload that is already published counts before the tick that
            // would otherwise act on it.
            biased;
            stop = shutdown.changed() => {
                // An error means that nobody is left to give the signal. It comes
                // at once every time, so going on would be a busy loop.
                if stop.is_err() || *shutdown.borrow() { return; }
            }
            event = events.recv() => {
                // Events rather than what a tick sees, which would miss a run that
                // begins and ends between two of them: a start that evicts a
                // service and then fails, for one.
                let unloaded = match event {
                    Ok(Event::ConfigReloaded { .. }) => {
                        lifecycles.learn(&deps.config.effective());
                        false
                    }
                    // The pledge of a start that is still making room, which has
                    // no state of its own. An event without one can also be about
                    // a service that had none, which gives nothing up.
                    Ok(Event::AllocationChanged { service, reservations, .. })
                        if lifecycles.is_on_demand(&service) =>
                    {
                        if reservations.is_empty() {
                            pledged.0.remove(&service).is_some()
                        } else {
                            pledged.add(&deps, service);
                            false
                        }
                    }
                    Ok(event) => is_on_demand_unload(&event, &lifecycles),
                    // Waiting for too long does less harm than not waiting.
                    Err(RecvError::Lagged(_)) => {
                        lifecycles.learn(&deps.config.effective());
                        pledged.catch_up(&deps, &lifecycles);
                        true
                    }
                    Err(RecvError::Closed) => return,
                };
                if unloaded {
                    last_unload = Some(Unload::now());
                }
                *deps.hold.0.lock() = return_wait(&deps, &lifecycles, &pledged, last_unload);
            }
            _ = tick.tick() => {
                let wait = return_wait(&deps, &lifecycles, &pledged, last_unload);
                *deps.hold.0.lock() = wait;
                if wait.is_none() {
                    re_ensure_persistent(&deps.registry, &deps.config.effective());
                }
            }
        }
    }
}

/// When an on-demand service gave up its memory: on the clock that the wait is
/// measured with, and on the one that people read.
#[derive(Clone, Copy)]
struct Unload {
    at: Instant,
    at_ms: i64,
}

impl Unload {
    fn now() -> Self {
        Self {
            at: Instant::now(),
            at_ms: ananke_time::now_unix_ms(),
        }
    }
}

/// What persistent services have to wait for now.
fn return_wait(
    deps: &PersistentWatchDeps,
    lifecycles: &Lifecycles,
    pledged: &Pledged,
    last_unload: Option<Unload>,
) -> Option<ReturnWait> {
    if any_on_demand_holds_memory(deps, lifecycles, pledged) {
        return Some(ReturnWait::OnDemandLoaded);
    }
    let delay_ms = deps.config.effective().daemon.persistent_return_delay_ms;
    let unload = last_unload?;
    (unload.at.elapsed() < Duration::from_millis(delay_ms)).then(|| ReturnWait::Delay {
        until_ms: unload.at_ms.saturating_add_unsigned(delay_ms),
    })
}

/// The last known lifecycle of every service that the config has named. A reload
/// can remove or rename a service while it is loaded, and what it was still
/// matters when it unloads after that.
#[derive(Default)]
struct Lifecycles(BTreeMap<SmolStr, Lifecycle>);

impl Lifecycles {
    fn learn(&mut self, effective: &EffectiveConfig) {
        let known = effective.services.iter();
        self.0.extend(known.map(|s| (s.name.clone(), s.lifecycle)));
    }

    /// A service that was never seen counts as on-demand. The rule that makes a
    /// persistent service yield takes it the same way.
    fn is_on_demand(&self, name: &str) -> bool {
        self.0.get(name) != Some(&Lifecycle::Persistent)
    }
}

/// Whether the event is an on-demand service giving up its memory. The steps
/// before that match as well, which is fine: the last one is what counts.
fn is_on_demand_unload(event: &Event, lifecycles: &Lifecycles) -> bool {
    match event {
        Event::StateChanged { service, from, .. } => {
            from.is_active() && lifecycles.is_on_demand(service)
        }
        _ => false,
    }
}

/// The on-demand services that have pledged memory, to tell when one gives it up.
/// Each has its supervisor, because a config reload takes a removed service out of
/// the registry before it has stopped.
#[derive(Default)]
struct Pledged(BTreeMap<SmolStr, Arc<SupervisorHandle>>);

impl Pledged {
    /// Add a service that has pledged memory. One that is no longer in the
    /// registry stays as it is.
    fn add(&mut self, deps: &PersistentWatchDeps, name: SmolStr) {
        if let Some(handle) = deps.registry.get(&name) {
            self.0.insert(name, handle);
        }
    }

    /// Make up for events that were missed. The table also has the manual
    /// reservations, which belong to no service.
    fn catch_up(&mut self, deps: &PersistentWatchDeps, lifecycles: &Lifecycles) {
        let table = deps.allocations.lock().clone();
        self.0.retain(|name, _| table.contains_key(name));
        for name in table.into_keys() {
            if lifecycles.is_on_demand(&name) {
                self.add(deps, name);
            }
        }
    }
}

/// Whether an on-demand service is loaded, or has claimed the memory to be. The
/// state alone does not tell: one that has reserved nothing is loaded without a
/// pledge, and one that is making room is idle with one.
///
/// A pledge counts only while there is a supervisor to release it, or one that
/// was left behind would keep persistent services away for good.
fn any_on_demand_holds_memory(
    deps: &PersistentWatchDeps,
    lifecycles: &Lifecycles,
    pledged: &Pledged,
) -> bool {
    let table = deps.allocations.lock();
    let registered = deps.registry.all();
    let registered = registered.iter().map(|(name, handle)| (name, handle));
    registered.chain(&pledged.0).any(|(name, handle)| {
        lifecycles.is_on_demand(name)
            && !handle.has_ended()
            && (handle.peek_state().is_active() || table.contains_key(name))
    })
}

fn re_ensure_persistent(registry: &SupervisorRegistry, effective: &EffectiveConfig) {
    for svc_cfg in effective.services.iter() {
        if svc_cfg.lifecycle != Lifecycle::Persistent {
            continue;
        }
        let Some(handle) = registry.get(&svc_cfg.name) else {
            continue;
        };
        // Read state via the lock-free mirror so the watcher doesn't
        // stack commands into the supervisor's bounded mailbox on
        // every tick. Without this, a supervisor backed up inside its
        // own `handle_idle_ensure` (serial drains, etc.) would deadlock
        // with the watcher when the mailbox fills.
        let peer_state = handle.peek_state();
        if !dormant(&peer_state) {
            continue;
        }
        let h = handle.clone();
        let name = svc_cfg.name.clone();
        tokio::spawn(async move {
            // An offer, which the supervisor may decline. A start that goes
            // ahead logs its own change of state.
            debug!(service = %name, dormant_state = %peer_state.name(), "re-ensuring persistent service");
            // No `enable()` here: a disabled service is never dormant, and
            // enabling would undo an operator's disable that raced the peek.
            let _ = h.ensure(crate::EnsureSource::BackgroundWatcher).await;
        });
    }
}

/// States from which a persistent service can be legally restarted
/// without operator intervention. `Failed` needs its retry backoff;
/// `Disabled`, whatever the reason, stays disabled until something
/// human-shaped intervenes.
pub fn dormant(state: &ServiceState) -> bool {
    matches!(state, ServiceState::Idle | ServiceState::Evicted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::DisableReason;

    #[test]
    fn dormant_matches_expected_states() {
        assert!(dormant(&ServiceState::Idle));
        assert!(dormant(&ServiceState::Evicted));

        assert!(!dormant(&ServiceState::Starting));
        assert!(!dormant(&ServiceState::Running));
        assert!(!dormant(&ServiceState::Draining));
        assert!(!dormant(&ServiceState::Stopped));
        assert!(!dormant(&ServiceState::Failed { retry_count: 0 }));
        assert!(!dormant(&ServiceState::Disabled {
            reason: DisableReason::UserDisabled,
        }));
        assert!(!dormant(&ServiceState::Disabled {
            reason: DisableReason::AutoRestartLoop,
        }));
    }
}
