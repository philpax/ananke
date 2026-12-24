//! Top-level daemon orchestration: wires config, DB, devices, supervisors,
//! proxies, signals, and retention together.
//!
//! Linux-coupled via `/proc` orphan reconciliation and the `signals` submodule.

pub mod app_state;
mod signals;

use std::{collections::BTreeSet, net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use ananke_allocator::AllocationTable;
use ananke_db::{Database, History, Rename, Renamed, logs::spawn as spawn_batcher, retention};
use ananke_devices::{GpuProbe, cpu, nvml::NvmlProbe};
use ananke_errors::ExpectedError;
use ananke_tracking::{activity::ActivityTable, inflight::InflightTable, progress::ProgressTable};
use parking_lot::Mutex;
use tokio::{net::TcpListener, sync::watch};
use tracing::{info, warn};

use crate::{
    config::manager::ConfigManager,
    daemon::{
        app_state::AppState,
        signals::{ShutdownKind, await_shutdown},
    },
    supervise::{SupervisorHandle, orphans::reconcile, registry::SupervisorRegistry, relocation},
};

pub async fn run() -> Result<(), ExpectedError> {
    init_tracing();

    let cli_config = parse_cli_config_arg();
    let config_path = crate::config::resolve_from_env(cli_config.as_deref())?;
    info!(config_path = %config_path.display(), "resolved config path");

    let events = ananke_events::EventBus::new();
    let config = ConfigManager::open(config_path.clone(), events.clone()).await?;
    let effective = config.effective().clone();
    let db = Database::open(&effective.daemon.data_dir.join("ananke.sqlite")).await?;
    apply_renames(&db, &config).await?;

    let probe: Option<Arc<dyn GpuProbe>> = match NvmlProbe::init() {
        Ok(p) => {
            for g in p.list() {
                info!(
                    gpu = g.id,
                    name = %g.name,
                    total_bytes = g.total_bytes,
                    driver_reserved_bytes = g.driver_reserved_bytes,
                    "detected GPU"
                );
            }
            Some(Arc::new(p) as Arc<dyn GpuProbe>)
        }
        Err(e) => {
            warn!(error = %e, "NVML init failed; falling back to CPU-only");
            None
        }
    };
    let system = ananke_system::SystemDeps::local();
    if let Ok(m) = cpu::read(system.proc.as_ref()) {
        info!(
            total = m.total_bytes,
            avail = m.available_bytes,
            "CPU memory"
        );
    }

    if let Some(moved) = db.take_relocation() {
        let left = relocation::survey(
            &moved,
            &configured_runtimes(&effective),
            system.proc.as_ref(),
            system.container_engine.as_ref(),
        )
        .await;
        relocation::report(&moved, &left);
    }

    // Resolve the stable owner UUID before any container reconciliation or
    // launch. A missing row is created once; a corrupt row disables the
    // container scan (owner is `None`) without blocking native provision.
    let owner_uuid = db.ensure_owner_uuid().await.ok();
    for disposition in reconcile(
        system.proc.as_ref(),
        system.container_engine.as_ref(),
        owner_uuid.as_deref(),
        &db,
    )
    .await
    {
        info!(?disposition, "orphan reconcile");
    }

    let batcher = spawn_batcher(db.clone());
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let rolling = ananke_tracking::rolling::RollingTable::with_events(events.clone());
    let observation = ananke_observation::ObservationTable::new();
    let registry = SupervisorRegistry::new();

    let shared_snapshot = ananke_observation::new_shared();
    let snapshotter_join = ananke_devices::snapshotter::spawn(
        shared_snapshot.clone(),
        probe,
        observation.clone(),
        registry.clone(),
        system.proc.clone(),
        shutdown_rx.clone(),
    );

    let activity = ActivityTable::new();
    activity.load_from_db(&db).await;
    let allocations = Arc::new(Mutex::new(AllocationTable::new()));
    let inflight = InflightTable::new();
    let progress = ProgressTable::new();

    // Persistent services start in priority-desc + name-asc order;
    // on_demand services are registered but remain idle.
    let mut ordered = effective.services.clone();
    ordered.sort_by(|a, b| {
        b.priority
            .cmp(&a.priority)
            .then_with(|| a.name.cmp(&b.name))
    });

    // Build AppState early — it holds only Arc-backed handles, and the
    // provisioner wants to pull `ProvisioningDeps` out of it. Supervisors
    // get registered into `app_state.registry` as `provision_service`
    // inserts them, so post-boot the state is complete.
    let app_state = AppState {
        config: config.clone(),
        registry: registry.clone(),
        allocations: allocations.clone(),
        snapshot: shared_snapshot.clone(),
        activity: activity.clone(),
        rolling: rolling.clone(),
        observation: observation.clone(),
        db: db.clone(),
        inflight: inflight.clone(),
        progress,
        batcher: batcher.clone(),
        events: events.clone(),
        system: system.clone(),
        estimate_cache: crate::supervise::estimate_cache::EstimateCacheHandle::new(),
        mirror_changed: ananke_events::ChangeSignal::new(),
        shutting_down: shutdown_rx.clone(),
        started_at: tokio::time::Instant::now(),
        reservations: crate::reservations::ReservationStore::default(),
    };
    // Reservations go into the allocation table before any service starts,
    // so persistent services are placed around them.
    crate::reservations::load(&app_state).await?;

    let provisioning_deps = app_state.provisioning_deps(shutdown_rx.clone());

    let mut supervisors: Vec<Arc<SupervisorHandle>> = Vec::new();
    let mut proxy_tasks = Vec::new();
    let mut balloon_tasks = Vec::new();
    for svc in ordered {
        let provisioned =
            crate::supervise::provision::provision_service(svc, &provisioning_deps).await?;
        supervisors.push(provisioned.handle);
        proxy_tasks.push(provisioned.proxy_task);
        if let Some(balloon) = provisioned.balloon_task {
            balloon_tasks.push(balloon);
        }
    }

    // Drain-on-remove + spawn-on-add reconciler. Threads the same
    // `ProvisioningDeps` that the boot loop used so a reload-added
    // service is spawned through exactly the same path.
    let reconciler_task = crate::supervise::reconciler::spawn(
        events.clone(),
        config.clone(),
        registry.clone(),
        Some(provisioning_deps.clone()),
        shutdown_rx.clone(),
    );

    // OpenAI listener (skipped entirely when `[openai_api] enabled = false`).
    let openai_server = if effective.daemon.openai_enabled {
        let openai_listen: SocketAddr =
            effective
                .daemon
                .openai_listen
                .parse()
                .map_err(|e: std::net::AddrParseError| {
                    ExpectedError::bind_failed(
                        effective.daemon.openai_listen.clone(),
                        e.to_string(),
                    )
                })?;
        let openai_router = crate::api::openai::router(app_state.clone()).layer(
            axum::extract::DefaultBodyLimit::max(effective.daemon.openai_max_body_bytes),
        );
        let openai_router = if effective.daemon.openai_allow_cors {
            openai_router.layer(
                tower_http::cors::CorsLayer::permissive()
                    .allow_headers(tower_http::cors::Any)
                    .allow_methods(tower_http::cors::Any)
                    .allow_origin(tower_http::cors::Any),
            )
        } else {
            openai_router
        };
        let openai_listener = TcpListener::bind(openai_listen)
            .await
            .map_err(|e| ExpectedError::bind_failed(openai_listen.to_string(), e.to_string()))?;
        let openai_shutdown = shutdown_rx.clone();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(openai_listener, openai_router)
                .with_graceful_shutdown(wait_shutdown(openai_shutdown))
                .await;
        });
        info!(%openai_listen, "openai listener bound");
        Some(handle)
    } else {
        info!("openai listener disabled by [openai_api] enabled = false");
        None
    };

    // Management listener.
    let mgmt_listen: SocketAddr =
        effective
            .daemon
            .management_listen
            .parse()
            .map_err(|e: std::net::AddrParseError| {
                ExpectedError::bind_failed(
                    effective.daemon.management_listen.clone(),
                    e.to_string(),
                )
            })?;
    let mgmt_router = crate::api::management::router(app_state.clone());
    let mgmt_listener = TcpListener::bind(mgmt_listen)
        .await
        .map_err(|e| ExpectedError::bind_failed(mgmt_listen.to_string(), e.to_string()))?;
    let mgmt_shutdown = shutdown_rx.clone();
    let mgmt_server = tokio::spawn(async move {
        let _ = axum::serve(mgmt_listener, mgmt_router)
            .with_graceful_shutdown(wait_shutdown(mgmt_shutdown))
            .await;
    });
    if !mgmt_listen.ip().is_loopback() {
        warn!(
            bind = %mgmt_listen,
            "management API reachable from the network — no authentication enabled; \
             trust your network perimeter (e.g. Tailscale) or terminate TLS + auth at a reverse proxy"
        );
    }
    info!(%mgmt_listen, "management listener bound");
    if effective.daemon.allow_external_services {
        warn!(
            "per-service reverse proxies reachable from the network — no authentication enabled; \
             trust your network perimeter (e.g. Tailscale) or terminate TLS + auth at a reverse proxy"
        );
    }

    let retention_task = tokio::spawn(retention::run_loop(db.clone(), shutdown_rx.clone()));
    let sampler_task =
        ananke_tracking::sampler::spawn(db.clone(), shared_snapshot.clone(), shutdown_rx.clone());
    let persistent_watcher_task = tokio::spawn(crate::supervise::persistent_watcher::run_loop(
        crate::supervise::PersistentWatchDeps {
            config: app_state.config.clone(),
            registry: app_state.registry.clone(),
            events: app_state.events.clone(),
        },
        shutdown_rx.clone(),
    ));

    let shutdown_kind = await_shutdown().await;
    info!(?shutdown_kind, "shutdown initiated");
    let _ = shutdown_tx.send(true);

    let drain_bound = match shutdown_kind {
        ShutdownKind::Graceful => Duration::from_millis(effective.daemon.shutdown_timeout_ms),
        ShutdownKind::Emergency => crate::daemon::signals::grace_for(shutdown_kind),
    };
    let drained = tokio::time::timeout(drain_bound, async {
        for sup in &supervisors {
            sup.shutdown().await;
        }
    })
    .await
    .is_ok();
    if !drained {
        warn!(
            timeout_ms = drain_bound.as_millis(),
            "drain did not finish within the shutdown timeout"
        );
    }
    sweep_containers_on_shutdown(&effective, &db, &system).await;

    for t in proxy_tasks {
        t.abort();
        let _ = t.await;
    }
    if let Some(handle) = openai_server {
        handle.abort();
        let _ = handle.await;
    }
    mgmt_server.abort();
    let _ = mgmt_server.await;
    snapshotter_join.abort();
    let _ = snapshotter_join.await;
    retention_task.abort();
    let _ = retention_task.await;
    sampler_task.abort();
    let _ = sampler_task.await;
    persistent_watcher_task.abort();
    let _ = persistent_watcher_task.await;
    for t in balloon_tasks {
        t.abort();
        let _ = t.await;
    }
    reconciler_task.abort();
    let _ = reconciler_task.await;

    batcher.flush().await;
    Ok(())
}

/// Give renamed services their rows and disables, before anything is
/// provisioned. A failure stops the boot: a service that lost its disable
/// could start.
pub async fn apply_renames(db: &Database, config: &ConfigManager) -> Result<(), ExpectedError> {
    let effective = config.effective().clone();
    let migrations = config.take_renames();
    let renames: Vec<_> = migrations
        .iter()
        .map(|m| Rename {
            old_name: &m.old_name,
            new_name: &m.new_name,
            old_name_in_use: effective.services.iter().any(|s| s.name == m.old_name),
        })
        .collect();
    let outcomes = db
        .apply_renames(&renames, History::Moves, ananke_time::now_unix_ms())
        .await?;
    for (m, outcome) in migrations.iter().zip(outcomes) {
        match outcome {
            Renamed::NotFound => warn!(
                old = %m.old_name, new = %m.new_name,
                "migrate_from matches no service in the database; remove it if the rename has been applied"
            ),
            Renamed::Moved => info!(old = %m.old_name, new = %m.new_name, "migrated service"),
            Renamed::Separate { disabled: true } => warn!(
                old = %m.old_name, new = %m.new_name,
                "service starts disabled, because its migrate_from names a disabled service; \
                 enable it, and remove migrate_from if the rename has been applied"
            ),
            Renamed::Separate { disabled: false } => info!(
                old = %m.old_name, new = %m.new_name,
                "migrate_from: the new name has a history of its own, which it keeps"
            ),
        }
    }
    Ok(())
}

async fn wait_shutdown(mut rx: watch::Receiver<bool>) {
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

/// Remove any container still carrying this installation's owner label.
///
/// A drain that finished has already removed its containers, so this is
/// normally a no-op listing. It matters when the drain did not finish: the
/// daemon exits at `shutdown_timeout`, and without this a slow-stopping
/// workload would outlive it, holding the VRAM it reserved until the next
/// start reconciled it away.
///
/// Bounded so a wedged runtime cannot hold shutdown open indefinitely, and
/// scoped to the runtimes the config actually names so it never probes one
/// the machine does not have.
async fn sweep_containers_on_shutdown(
    effective: &ananke_config::validate::EffectiveConfig,
    db: &Database,
    system: &ananke_system::SystemDeps,
) {
    let runtimes = configured_runtimes(effective);
    if runtimes.is_empty() {
        return;
    }
    let Ok(Some(owner)) = db.owner_uuid().await else {
        return;
    };

    let swept = tokio::time::timeout(SHUTDOWN_SWEEP_BOUND, async {
        let skip = BTreeSet::new();
        for runtime in &runtimes {
            let engine = system.container_engine.for_executable(runtime);
            for removal in
                crate::supervise::orphans::remove_owned_containers(engine.as_ref(), &owner, &skip)
                    .await
            {
                warn!(
                    runtime = %runtime,
                    container = %removal.name,
                    removed = removal.removed,
                    "container outlived its drain; removed on shutdown"
                );
            }
        }
    })
    .await;
    if swept.is_err() {
        warn!("container sweep did not finish before the shutdown bound");
    }
}

/// The runtime binaries the config's container services use.
///
/// Keyed by the executable each service would actually run, not by the
/// runtime's bare name: a service naming a store path or a wrapper is only
/// reachable through that binary.
fn configured_runtimes(effective: &ananke_config::validate::EffectiveConfig) -> BTreeSet<String> {
    effective
        .services
        .iter()
        .filter_map(|svc| svc.container.as_ref())
        .map(|container| {
            container
                .runtime_executable
                .clone()
                .unwrap_or_else(|| container.runtime.executable().to_string())
        })
        .collect()
}

/// Cap on the shutdown container sweep, so an unresponsive runtime CLI
/// cannot stop the daemon from exiting.
const SHUTDOWN_SWEEP_BOUND: Duration = Duration::from_secs(15);

fn parse_cli_config_arg() -> Option<PathBuf> {
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--config" {
            return args.next().map(PathBuf::from);
        }
        if let Some(rest) = a.strip_prefix("--config=") {
            return Some(PathBuf::from(rest));
        }
    }
    None
}

fn init_tracing() {
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_target(true)
        .with_writer(std::io::stderr)
        .init();
}
