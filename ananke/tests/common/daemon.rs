//! A daemon that can be stopped, crashed, and started again over the same
//! database, for tests that rename services.

use std::{path::Path, sync::Arc, time::Duration};

use ananke::{
    config::manager::ConfigManager,
    daemon::{app_state::AppState, apply_renames},
    supervise::{
        EnsureSource,
        provision::provision_service,
        reconciler,
        registry::SupervisorRegistry,
        state::{DisableReason, ServiceState},
    },
};
use ananke_events::EventBus;
use ananke_system::{Fs, InMemoryFs};

use crate::common::TestHarness;

/// One service of a config: its name, its `migrate_from`, and which service it
/// really is. The last is the command it runs, so a rename keeps it.
pub type Service = (&'static str, Option<&'static str>, &'static str);

pub const PATH: &str = "/cfg/ananke.toml";

pub fn toml(services: &[Service]) -> String {
    services
        .iter()
        .map(|(name, migrate_from, command)| {
            // One port per name, as an operator would keep it.
            let port = 20_000 + name.bytes().fold(0u16, |h, b| h.wrapping_mul(31) ^ u16::from(b)) % 20_000;
            let migrate_from = migrate_from
                .map(|old| format!("migrate_from = \"{old}\"\n"))
                .unwrap_or_default();
            format!(
                "[[service]]\nname = \"{name}\"\ntemplate = \"command\"\ncommand = [\"{command}\"]\n\
                 port = {port}\nlifecycle = \"persistent\"\nhealth.http = \"\"\n\
                 devices.placement = \"cpu-only\"\n\
                 allocation = {{ mode = \"static\", reserve_gb = 1 }}\n{migrate_from}"
            )
        })
        .collect()
}

/// A daemon over the harness's database, which outlives it.
pub struct Daemon {
    pub state: AppState,
    stop: tokio::sync::watch::Sender<bool>,
    reconciler: tokio::task::JoinHandle<()>,
}

impl Daemon {
    pub async fn boot(h: &TestHarness, services: &[Service]) -> Self {
        Self::boot_from(h, InMemoryFs::new(), &toml(services)).await
    }

    /// The steps of `daemon::run` that concern services. `fs` has the models
    /// that `config` names.
    pub async fn boot_from(h: &TestHarness, fs: InMemoryFs, config: &str) -> Self {
        fs.write(Path::new(PATH), config.as_bytes()).unwrap();
        let events = EventBus::new();
        let config = ConfigManager::open_with_fs(PATH.into(), events.clone(), Arc::new(fs))
            .await
            .unwrap();
        let state = AppState {
            config: config.clone(),
            registry: SupervisorRegistry::new(),
            events: events.clone(),
            ..h.state.clone()
        };
        apply_renames(&state.db, &config).await.unwrap();
        let (stop, stopped) = tokio::sync::watch::channel(false);
        let provisioning = state.provisioning_deps(stopped.clone());
        for svc in config.effective().services.clone() {
            provision_service(svc, &provisioning).await.unwrap();
        }
        let registry = state.registry.clone();
        let reconciler = reconciler::spawn(events, config, registry, Some(provisioning), stopped);
        settle().await;
        Self {
            state,
            stop,
            reconciler,
        }
    }

    pub async fn reload(&self, services: &[Service]) {
        self.reload_from(toml(services)).await;
    }

    pub async fn reload_from(&self, config: String) {
        let (_, hash) = self.state.config.raw();
        self.state.config.apply(config, hash).await.unwrap();
        settle().await;
    }

    pub async fn shut_down(self) {
        self.stop.send(true).unwrap();
        self.reconciler.await.unwrap();
        for (_, handle) in self.state.registry.all() {
            handle.shutdown().await;
        }
        settle().await;
    }

    pub async fn request(&self, name: &str) {
        let handle = self.state.registry.get(name).unwrap();
        // A supervisor that is draining answers only afterwards.
        let request = handle.ensure(EnsureSource::UserRequest);
        _ = tokio::time::timeout(Duration::from_millis(10), request).await;
    }

    pub async fn request_all(&self) {
        for name in self.state.registry.names() {
            self.request(&name).await;
        }
    }

    /// Stop without shutting anything down.
    pub async fn crash(self) {
        self.reconciler.abort();
        _ = self.reconciler.await;
    }

    pub fn is_disabled(&self, name: &str) -> bool {
        let handle = self.state.registry.get(name).expect("a configured service");
        handle.peek_state()
            == ServiceState::Disabled {
                reason: DisableReason::UserDisabled,
            }
    }
}

/// Virtual time for the daemon to finish what it is doing.
pub async fn settle() {
    tokio::time::sleep(Duration::from_secs(20)).await;
}
