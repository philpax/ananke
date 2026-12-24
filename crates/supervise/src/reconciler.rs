//! Reconcile live supervisors with the current `EffectiveConfig`.
//!
//! Subscribes to the daemon event bus. On each `ConfigReloaded`, the
//! reconciler cross-references the change list with the new effective
//! config, taking every removal before any addition:
//!
//! - Services **removed** from the config: the reconciler takes every
//!   handle out of the registry and closes every per-service HTTP proxy
//!   listener, so the public ports are free for whoever is added next, and
//!   then shuts the supervisors down together (via `shutdown()`, which
//!   SIGTERMs the child and cleans up the allocation table). New
//!   connections to the ports are refused, and idle ones close. A response
//!   in flight is not waited for: it is cut short when the child exits or
//!   is killed, and its connection closes after it.
//! - Services **renamed** with `migrate_from`: a removal and an addition,
//!   with [`apply_migrations`] in between to hand the old name's
//!   database rows to the new one. By then the old supervisor has stopped,
//!   so it can write nothing more under them.
//! - Services **added** to the config: the reconciler calls
//!   [`provision_service`] to spawn a supervisor, bind the
//!   proxy listener, spawn the balloon resolver if the service is
//!   dynamic, and (for persistent services) fire the implicit `ensure()`.
//!   This mirrors the daemon's boot loop exactly, so added services
//!   behave as if they had been present at boot. They wait for the
//!   removed services to stop.

use std::sync::Arc;

use ananke_api::events::Event;
use ananke_config::{EffectiveConfig, ServiceConfig, manager::ConfigManager};
use ananke_events::EventBus;
use futures::future::join_all;
use smol_str::SmolStr;
use tokio::sync::{broadcast::error::RecvError, watch};
use tracing::{error, info, warn};

use crate::{
    provision::{ProvisioningDeps, apply_migrations, provision_service},
    registry::SupervisorRegistry,
};

/// Spawn the reconciler task. Returns a `JoinHandle` so the caller can
/// await it on daemon shutdown. The task exits when `shutdown_rx` fires
/// true or the event bus sender is dropped.
///
/// `provisioning` is optional so lib-level tests (which don't need the
/// add-service path) can pass `None`. Production always supplies it so
/// reload-add actually provisions.
pub fn spawn(
    events: EventBus,
    config: Arc<ConfigManager>,
    registry: SupervisorRegistry,
    provisioning: Option<ProvisioningDeps>,
    mut shutdown_rx: watch::Receiver<bool>,
) -> tokio::task::JoinHandle<()> {
    let mut rx = events.subscribe();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        return;
                    }
                }
                ev = rx.recv() => match ev {
                    Ok(Event::ConfigReloaded { changed_services, .. }) => {
                        handle_reload(&config, &registry, provisioning.as_ref(), &changed_services).await;
                    }
                    Ok(_) => {}
                    Err(RecvError::Lagged(n)) => {
                        warn!(dropped = n, "reload reconciler lagged on event bus");
                    }
                    Err(RecvError::Closed) => return,
                }
            }
        }
    })
}

async fn handle_reload(
    config: &ConfigManager,
    registry: &SupervisorRegistry,
    provisioning: Option<&ProvisioningDeps>,
    changed: &[SmolStr],
) {
    // `changed` holds only additions and removals. Every removal goes first,
    // whatever the names: an addition may need the port or the memory that a
    // removal gives back, as both halves of a rename do, and a proxy whose
    // bind fails is not retried.
    //
    // Each addition takes the config as it is by then: an edit to a service
    // that is not up yet appears in no change list, so nothing later would
    // correct it. The removals have to be as recent. An edit can turn an
    // addition into the new name of a service that was staying.
    for name in changed {
        let live = stop_removed(config, registry, provisioning).await;
        let Some(svc) = find_service(&live, name) else {
            continue;
        };
        // Already supervised: the event is stale, and edits reach a live
        // supervisor through its `current_svc()` read at Ensure time.
        if registry.get(name).is_some() {
            continue;
        }
        let Some(prov) = provisioning else {
            warn!(%name, "reload added a service but reconciler has no provisioning deps; supervisor not spawned");
            continue;
        };
        info!(%name, "provisioning service added by config reload");
        apply_migrations(&prov.db, config, registry).await;
        if let Err(e) = provision_service(svc, prov).await {
            error!(%name, error = %e, "provisioning failed for reload-added service");
        }
    }
}

/// Stop every supervised service that the config no longer has, and return the
/// config that had none left to stop. The drains can take minutes, and the
/// config can change again meanwhile, so this looks again after each round.
async fn stop_removed(
    config: &ConfigManager,
    registry: &SupervisorRegistry,
    provisioning: Option<&ProvisioningDeps>,
) -> Arc<EffectiveConfig> {
    loop {
        let live = config.effective().clone();
        let removed: Vec<_> = registry
            .names()
            .into_iter()
            .filter(|name| find_service(&live, name).is_none())
            .filter_map(|name| registry.remove(&name).map(|handle| (name, handle)))
            .collect();
        if removed.is_empty() {
            return live;
        }
        for (name, _) in &removed {
            info!(%name, "draining service removed by config reload");
            if let Some(prov) = provisioning {
                prov.proxies.close(name).await;
            }
        }
        join_all(removed.iter().map(|(_, handle)| handle.shutdown())).await;
    }
}

fn find_service(config: &EffectiveConfig, name: &str) -> Option<ServiceConfig> {
    config.services.iter().find(|svc| svc.name == name).cloned()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ananke_allocator::AllocationTable;
    use ananke_config::{
        EffectiveConfig, Lifecycle, validate::test_fixtures::minimal_llama_cpp_service,
    };
    use ananke_db::{Database, logs::spawn as spawn_batcher};
    use ananke_devices::Allocation;
    use ananke_observation::ObservationTable;
    use ananke_tracking::{
        activity::ActivityTable, inflight::InflightTable, rolling::RollingTable,
    };
    use parking_lot::Mutex;
    use smol_str::SmolStr;
    use tokio::sync::watch;

    use super::*;
    use crate::{SupervisorDeps, SupervisorInit, spawn_supervisor};

    /// Spawn a supervisor pointing at the given `EffectiveConfig` and insert
    /// it into the registry. Returns the registry + event bus the reconciler
    /// needs.
    async fn fixture(
        services: Vec<ananke_config::ServiceConfig>,
    ) -> (SupervisorRegistry, EventBus, Arc<ConfigManager>) {
        let effective = EffectiveConfig {
            daemon: ananke_config::DaemonSettings::default(),
            services: services.clone(),
        };
        let events = EventBus::new();
        let config = ConfigManager::in_memory(effective.clone(), events.clone());
        let registry = SupervisorRegistry::new();

        let db = Database::open_in_memory().await.unwrap();
        let batcher = spawn_batcher(db.clone());
        let activity = ActivityTable::new();
        let allocations = Arc::new(Mutex::new(AllocationTable::new()));
        let rolling = RollingTable::new();
        let observation = ObservationTable::new();
        let deps = SupervisorDeps {
            db: db.clone(),
            batcher,
            snapshot: ananke_observation::new_shared(),
            allocations: allocations.clone(),
            rolling,
            observation,
            registry: registry.clone(),
            config: config.clone(),
            events: events.clone(),
            system: ananke_system::SystemDeps::fake().0,
            inflight: ananke_tracking::inflight::InflightTable::new(),
            activity: activity.clone(),
            estimate_cache: crate::estimate_cache::EstimateCacheHandle::new(),
            mirror_changed: ananke_events::ChangeSignal::new(),
        };

        for svc in services {
            let service_id = db.upsert_service(&svc.name, 0).await.unwrap();
            let init = SupervisorInit {
                identity: crate::ServiceIdentity::from_service(&svc),
                allocation: Allocation::from_override(&svc.placement_override),
                service_id,
                last_activity: activity.get_or_init(&svc.name),
                inflight: InflightTable::new().counter(&svc.name),
                disabled: false,
            };
            let handle = Arc::new(spawn_supervisor(init, svc.clone(), deps.clone()));
            registry.insert(svc.name.clone(), handle);
        }

        (registry, events, config)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn removed_service_is_drained_and_dropped_from_registry() {
        let svc_a = {
            let mut s = minimal_llama_cpp_service("a");
            s.lifecycle = Lifecycle::OnDemand;
            s
        };
        let svc_b = {
            let mut s = minimal_llama_cpp_service("b");
            s.lifecycle = Lifecycle::OnDemand;
            s
        };
        let (registry, events, config) = fixture(vec![svc_a.clone(), svc_b.clone()]).await;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let join = spawn(
            events.clone(),
            config.clone(),
            registry.clone(),
            None,
            shutdown_rx,
        );

        // Simulate the apply() path by publishing a ConfigReloaded whose
        // changed_services includes "b" — but first mutate the config so
        // the reconciler sees "b" as no longer live.
        let new_effective = EffectiveConfig {
            daemon: config.effective().daemon.clone(),
            services: vec![svc_a.clone()],
        };
        config.swap_effective_for_test(new_effective);

        events.publish(Event::ConfigReloaded {
            at_ms: 0,
            changed_services: vec![SmolStr::new("b")],
        });

        // Wait for the reconciler to observe + drain. shutdown() on a
        // minimal on-demand supervisor that never Ran completes fast, but
        // give the broadcast + actor loop a tick.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(500);
        while registry.get("b").is_some() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        assert!(registry.get("a").is_some(), "a should stay registered");
        assert!(
            registry.get("b").is_none(),
            "b should be drained and dropped"
        );

        let _ = shutdown_tx.send(true);
        let _ = join.await;
    }
}
