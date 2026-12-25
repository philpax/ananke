//! Owns the raw TOML + parsed `EffectiveConfig` plus all disk I/O for the
//! config file. `AppState` holds this rather than an `EffectiveConfig`
//! directly, so a reload swaps one shared value.

use std::{io, path::PathBuf, sync::Arc, time::Duration};

use ananke_api::{config::validate::ValidationError, events::Event};
use ananke_errors::ExpectedError;
use ananke_events::EventBus;
use arc_swap::ArcSwap;
use base64::{Engine, engine::general_purpose::STANDARD as B64};
use parking_lot::{Mutex, RwLock};
use sha2::{Digest, Sha256};
use smol_str::SmolStr;
use tracing::{info, warn};

use crate::{
    EffectiveConfig, Migration, load_config_with_fs, reload_config_with_fs, validate::LivePorts,
};

/// Base64-encoded SHA-256 of the raw TOML bytes. Callers treat it as opaque.
pub type ConfigHash = String;

/// Shared owner of config state. Cloned via `Arc<ConfigManager>`.
pub struct ConfigManager {
    raw: RwLock<String>,
    effective: ArcSwap<EffectiveConfig>,
    path: PathBuf,
    events: EventBus,
    _watcher: RwLock<Option<notify::RecommendedWatcher>>,
    renames: Mutex<Renames>,
    /// See [`Self::hold_port`].
    running_ports: RunningPorts,
    /// Held from before a new config is checked until it is in force, so that
    /// what comes into force is what was checked, against the config that it
    /// replaces.
    reloading: Mutex<()>,
    fs: Arc<dyn ananke_fs::Fs>,
}

/// The private port of each live child, with the service that it belongs to.
/// No port is in it twice.
type RunningPorts = Arc<Mutex<Vec<(u16, SmolStr)>>>;

/// Keeps a private port for one child of a service until it is dropped.
pub struct PortHold {
    ports: RunningPorts,
    port: u16,
}

impl PortHold {
    /// The port that is held.
    pub fn port(&self) -> u16 {
        self.port
    }
}

impl Drop for PortHold {
    fn drop(&mut self) {
        self.ports.lock().retain(|(port, _)| *port != self.port);
    }
}

/// A child cannot have a private port, because another one is still on it.
#[derive(Debug)]
pub struct PortInUse {
    /// The port that was asked for.
    pub port: u16,
    /// The service whose child is on it.
    pub service: SmolStr,
}

impl std::fmt::Display for PortInUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self { port, service } = self;
        write!(f, "private port {port} is in use by service {service}")
    }
}

impl std::error::Error for PortInUse {}

/// The renames that `migrate_from` fields declare.
#[derive(Default)]
struct Renames {
    /// Those of the current config, whether or not they have been applied.
    declared: Vec<Migration>,
    /// Those not taken yet, oldest first.
    pending: Vec<Migration>,
}

/// Failure modes from `ConfigManager::apply`.
#[derive(Debug)]
pub enum ApplyError {
    /// The caller's hash does not match the current server-side hash.
    HashMismatch {
        /// The hash the server currently holds, for the caller to diff against.
        server_hash: ConfigHash,
    },
    /// The new TOML failed validation.
    Invalid(Vec<ValidationError>),
    /// Writing the file to disk failed.
    PersistFailed(io::Error),
}

impl std::fmt::Display for ApplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HashMismatch { server_hash } => {
                write!(f, "hash mismatch (server: {server_hash})")
            }
            Self::Invalid(errors) => write!(f, "invalid config ({} errors)", errors.len()),
            Self::PersistFailed(e) => write!(f, "persist failed: {e}"),
        }
    }
}

impl std::error::Error for ApplyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::PersistFailed(e) => Some(e),
            Self::HashMismatch { .. } | Self::Invalid(_) => None,
        }
    }
}

impl ConfigManager {
    /// Load the config from disk, construct the manager, and spawn the
    /// `notify` watcher. The returned `Arc<ConfigManager>` is thread-safe and
    /// inexpensive to clone. Uses [`ananke_fs::LocalFs`] for all
    /// filesystem I/O — tests with synthetic configs should use [`Self::open_with_fs`].
    pub async fn open(path: PathBuf, events: EventBus) -> Result<Arc<Self>, ExpectedError> {
        Self::open_with_fs(path, events, Arc::new(ananke_fs::LocalFs)).await
    }

    /// Variant of [`Self::open`] that uses an explicit filesystem. Production
    /// passes `LocalFs`; tests can pass an `InMemoryFs`.
    pub async fn open_with_fs(
        path: PathBuf,
        events: EventBus,
        fs: Arc<dyn ananke_fs::Fs>,
    ) -> Result<Arc<Self>, ExpectedError> {
        let raw = fs
            .read_to_string(&path)
            .map_err(|e| ExpectedError::config_unparseable(path.clone(), e.to_string()))?;
        let (effective, migrations) = load_config_with_fs(&path, fs.as_ref(), &raw)?;
        let this = Arc::new(Self {
            raw: RwLock::new(raw),
            effective: ArcSwap::from_pointee(effective),
            path: path.clone(),
            events,
            _watcher: RwLock::new(None),
            renames: Mutex::new(Renames {
                declared: migrations.clone(),
                pending: migrations,
            }),
            running_ports: RunningPorts::default(),
            reloading: Mutex::new(()),
            fs,
        });
        this.spawn_watcher();
        Ok(this)
    }

    /// Build a manager from a pre-parsed `EffectiveConfig` without touching
    /// disk or spawning a watcher. Intended for tests + any caller that has
    /// already loaded the config through another path.
    pub fn in_memory(effective: EffectiveConfig, events: EventBus) -> Arc<Self> {
        Arc::new(Self {
            raw: RwLock::new(String::new()),
            effective: ArcSwap::from_pointee(effective),
            path: std::path::PathBuf::from("<in-memory>"),
            events,
            _watcher: RwLock::new(None),
            renames: Mutex::default(),
            running_ports: RunningPorts::default(),
            reloading: Mutex::new(()),
            fs: Arc::new(ananke_fs::InMemoryFs::new()),
        })
    }

    /// Swap the in-memory effective config without persisting or publishing.
    /// Tests use this to stage the "post-reload" state before firing the
    /// `ConfigReloaded` event manually. Never used by production code.
    ///
    /// Lib-side tests use this directly; integration tests (compiled as
    /// their own binaries) reach it through the `test-fakes` feature gate.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn swap_effective_for_test(&self, new: EffectiveConfig) {
        self.effective.store(Arc::new(new));
    }

    /// Return the raw TOML content and its hash as a pair.
    pub fn raw(&self) -> (String, ConfigHash) {
        let raw = self.raw.read().clone();
        let hash = hash_of(&raw);
        (raw, hash)
    }

    /// Return a guard giving cheap access to the current `EffectiveConfig`.
    ///
    /// The guard derefs to `&EffectiveConfig`, so field access is transparent
    /// while the guard is held.
    pub fn effective(&self) -> arc_swap::Guard<Arc<EffectiveConfig>> {
        self.effective.load()
    }

    /// The path of the config file on disk.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Whether the config file can be written to. Used by the API to
    /// tell the frontend whether to start the editor in read-only mode.
    pub fn writable(&self) -> bool {
        self.fs.writable(&self.path)
    }

    /// Validate the given TOML without touching disk or the in-memory cache.
    pub fn validate(&self, toml: &str) -> Result<(), Vec<ValidationError>> {
        validate_toml(self.fs.as_ref(), &self.path, toml)
    }

    /// Claim `port` for a child of `service` that is about to be launched, until
    /// the returned hold is dropped.
    ///
    /// Nothing may be launched without it. The config alone does not keep two
    /// children off one port: it can change while they run, and several
    /// services can fix the same one. A second child would be probed, and its
    /// requests answered, by the first.
    pub fn hold_port(&self, service: SmolStr, port: u16) -> Result<PortHold, PortInUse> {
        let mut running = self.running_ports.lock();
        if let Some(in_use) = find_holder(&running, port) {
            return Err(in_use);
        }
        running.push((port, service));
        Ok(PortHold {
            ports: self.running_ports.clone(),
            port,
        })
    }

    /// What [`Self::hold_port`] would fail with now, for a start that has yet to
    /// make room for itself.
    pub fn port_in_use(&self, port: u16) -> Option<PortInUse> {
        find_holder(&self.running_ports.lock(), port)
    }

    /// The private port that the child of `service` was launched on, if it has
    /// one. The config may have another by now, for the next start. Do not
    /// forward a request there instead: another service's child can be on it.
    pub fn child_port(&self, service: &str) -> Option<u16> {
        let running = self.running_ports.lock();
        // The latest, if a removed service is back before its old child is gone.
        let child = running.iter().rev().find(|(_, holder)| holder == service)?;
        Some(child.0)
    }

    fn live_ports(&self) -> LivePorts {
        let running = self.running_ports.lock();
        LivePorts::new(&self.effective(), running.iter().map(|(port, _)| *port))
    }

    /// Take the renames that the config has brought about since the last call:
    /// all that it declares at first, and then those of each reload. After
    /// reading [`Self::effective`], this returns the renames of every service
    /// seen there.
    pub fn take_renames(&self) -> Vec<Migration> {
        std::mem::take(&mut self.renames.lock().pending)
    }

    /// Put `renames` back in front of any that have come up since they were
    /// taken, for the next [`Self::take_renames`].
    pub fn requeue_renames(&self, renames: Vec<Migration>) {
        self.renames.lock().pending.splice(0..0, renames);
    }

    /// Validate the new TOML, hash-check it against `if_match`, persist it
    /// to disk, update the in-memory snapshot, and publish `ConfigReloaded`.
    pub async fn apply(
        self: &Arc<Self>,
        new_toml: String,
        if_match: ConfigHash,
    ) -> Result<(), ApplyError> {
        let _reloading = self.reloading.lock();
        {
            let (current_raw, current_hash) = self.raw();
            if current_hash != if_match {
                return Err(ApplyError::HashMismatch {
                    server_hash: current_hash,
                });
            }
            if current_raw == new_toml {
                return Ok(());
            }
        }

        let loaded = self
            .load(&new_toml)
            .map_err(|e| ApplyError::Invalid(validation_errors(&e)))?;
        persist_atomically(self.fs.as_ref(), &self.path, &new_toml)
            .map_err(ApplyError::PersistFailed)?;
        self.install(new_toml, loaded);
        Ok(())
    }

    fn reload_from_disk(self: &Arc<Self>) {
        let _reloading = self.reloading.lock();
        let raw = match self.fs.read_to_string(&self.path) {
            Ok(s) => s,
            Err(e) => {
                warn!(error = %e, "config reload: read failed");
                return;
            }
        };
        {
            let current = self.raw.read();
            if *current == raw {
                // File content matches the in-memory buffer (typical after a PUT-triggered notify fire).
                return;
            }
        }
        match self.load(&raw) {
            Ok(loaded) => self.install(raw, loaded),
            Err(e) => warn!(error = %e, "config reload: validate failed; keeping live config"),
        }
    }

    /// Load `raw` as the config that comes after the one in force.
    fn load(&self, raw: &str) -> Result<(EffectiveConfig, Vec<Migration>), ExpectedError> {
        reload_config_with_fs(&self.path, self.fs.as_ref(), raw, self.live_ports())
    }

    /// Put a config in force that [`Self::load`] made of `raw`. The caller holds
    /// `reloading` for both.
    fn install(&self, raw: String, (effective, migrations): (EffectiveConfig, Vec<Migration>)) {
        let previous = self.effective.load_full();
        let changed = diff_services(&previous, &effective);
        *self.raw.write() = raw;
        {
            // Held across the store, so that nobody can see the new services
            // and find their renames missing.
            let mut renames = self.renames.lock();
            let brought = renames_of_reload(
                &Declared {
                    config: &previous,
                    renames: &renames.declared,
                },
                &Declared {
                    config: &effective,
                    renames: &migrations,
                },
            );
            renames.pending.extend(brought);
            renames.declared = migrations;
            self.effective.store(Arc::new(effective));
        }
        info!(?changed, "config reloaded");
        self.events.publish(Event::ConfigReloaded {
            at_ms: ananke_time::now_unix_ms(),
            changed_services: changed,
        });
    }

    fn spawn_watcher(self: &Arc<Self>) {
        use notify::{RecursiveMode, Watcher};
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let dir = self.path.parent().map(|p| p.to_path_buf());
        let target = self.path.clone();
        let mut watcher = match notify::recommended_watcher(move |res: Result<notify::Event, _>| {
            if let Ok(ev) = res
                && ev.paths.iter().any(|p| p == &target)
            {
                let _ = tx.send(());
            }
        }) {
            Ok(w) => w,
            Err(e) => {
                warn!(error = %e, "notify watcher init failed");
                return;
            }
        };
        if let Some(d) = &dir
            && let Err(e) = watcher.watch(d, RecursiveMode::NonRecursive)
        {
            warn!(error = %e, path = %d.display(), "notify watch failed");
            return;
        }
        *self._watcher.write() = Some(watcher);

        let me = Arc::clone(self);
        tokio::spawn(async move {
            let mut debounce = tokio::time::interval(Duration::from_millis(500));
            debounce.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            debounce.tick().await;
            let mut pending = false;
            loop {
                tokio::select! {
                    msg = rx.recv() => match msg {
                        Some(()) => { pending = true; }
                        None => return,
                    },
                    _ = debounce.tick(), if pending => {
                        pending = false;
                        me.reload_from_disk();
                    }
                }
            }
        });
    }
}

/// The renames that a reload brings about: those that it declares, and those
/// that follow from an earlier one that it no longer declares.
///
/// A rename that the config declared already is a new one if the service under
/// its old name has left the config or been renamed onto: `migrate_from` then
/// refers to another service than before.
///
/// Taking back `old` -> `new` leaves the service that was `new` to whichever
/// service now has the name `old` or is renamed from it: the edit was undone,
/// or the new name corrected. That holds for a service that the edit adds, or
/// redefines while removing `new`. Dropping `migrate_from` from a service that
/// stays, or removing the service, takes nothing back.
fn renames_of_reload(previous: &Declared<'_>, next: &Declared<'_>) -> Vec<Migration> {
    // From sources to dependents, to see which old names have changed hands.
    let mut declared: Vec<&Migration> = Vec::new();
    for m in next.renames.iter().rev() {
        let left = previous.has(&m.old_name) && !next.has(&m.old_name);
        let renamed_onto = declared.iter().any(|d| d.new_name == m.old_name);
        if !previous.renames.contains(m) || left || renamed_onto {
            declared.insert(0, m);
        }
    }
    // Undoing renames undoes their order too.
    let taken_back = previous
        .renames
        .iter()
        .rev()
        .filter(|m| !next.renames.contains(m));
    let implied = taken_back.flat_map(|m| {
        next.config
            .services
            .iter()
            .map(|s| &s.name)
            .filter(|name| **name == m.old_name || next.origin(name) == Some(&m.old_name))
            .filter(|name| {
                let redefined = previous.origin(name) != next.origin(name);
                !previous.has(name) || (redefined && !next.has(&m.new_name))
            })
            .map(|name| Migration {
                old_name: m.new_name.clone(),
                new_name: name.clone(),
            })
    });
    let mut brought: Vec<_> = declared.into_iter().cloned().collect();
    for rename in implied {
        if !brought.contains(&rename) {
            brought.push(rename);
        }
    }
    brought
}

/// A config with the renames that it declares.
struct Declared<'a> {
    config: &'a EffectiveConfig,
    renames: &'a [Migration],
}

impl Declared<'_> {
    fn has(&self, name: &str) -> bool {
        self.config.services.iter().any(|s| s.name == name)
    }

    /// The name that `name` says it was renamed from.
    fn origin(&self, name: &str) -> Option<&SmolStr> {
        let rename = self.renames.iter().find(|m| m.new_name == name)?;
        Some(&rename.old_name)
    }
}

fn find_holder(running: &[(u16, SmolStr)], port: u16) -> Option<PortInUse> {
    let (_, service) = running.iter().find(|(held, _)| *held == port)?;
    Some(PortInUse {
        port,
        service: service.clone(),
    })
}

fn hash_of(s: &str) -> ConfigHash {
    let digest = Sha256::digest(s.as_bytes());
    B64.encode(digest)
}

fn persist_atomically(
    fs: &dyn ananke_fs::Fs,
    path: &std::path::Path,
    content: &str,
) -> io::Result<()> {
    // Write sibling tempfile then atomic rename onto `path`. On POSIX,
    // `rename` within a single filesystem is atomic, so a partial write
    // can never be observed at `path`.
    let parent = path.parent().unwrap_or(std::path::Path::new("."));
    let basename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let tmp = parent.join(format!(".{basename}.{}.tmp", std::process::id()));
    fs.write(&tmp, content.as_bytes())?;
    match fs.rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs.remove_file(&tmp);
            Err(e)
        }
    }
}

fn validate_toml(
    fs: &dyn ananke_fs::Fs,
    path: &std::path::Path,
    content: &str,
) -> Result<(), Vec<ValidationError>> {
    // Parse + validate + preflight against the current filesystem without
    // touching `path` itself. `load_config_with_fs` takes the raw TOML
    // directly so we don't need a sibling tempfile.
    match load_config_with_fs(path, fs, content) {
        Ok(_) => Ok(()),
        Err(e) => Err(validation_errors(&e)),
    }
}

fn validation_errors(e: &ExpectedError) -> Vec<ValidationError> {
    vec![ValidationError {
        line: 0,
        column: 0,
        message: e.to_string(),
    }]
}

fn diff_services(old: &EffectiveConfig, new: &EffectiveConfig) -> Vec<smol_str::SmolStr> {
    use std::collections::BTreeSet;
    let old_names: BTreeSet<_> = old.services.iter().map(|s| s.name.clone()).collect();
    let new_names: BTreeSet<_> = new.services.iter().map(|s| s.name.clone()).collect();
    let mut changed = Vec::new();
    for name in &new_names {
        if !old_names.contains(name) {
            changed.push(name.clone());
        }
    }
    for name in &old_names {
        if !new_names.contains(name) {
            changed.push(name.clone());
        }
    }
    changed.sort();
    changed.dedup();
    changed
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use ananke_fs::{Fs, InMemoryFs};
    use ananke_gguf::keys;

    use super::*;

    /// Minimal but structurally valid GGUF v3 bytes so the config preflight
    /// (which calls `gguf::read`) accepts the referenced path.
    fn synth_gguf_bytes() -> Vec<u8> {
        let mut bytes = Vec::<u8>::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        bytes.extend_from_slice(&1u64.to_le_bytes()); // kv_count
        let arch_key = keys::ARCHITECTURE;
        bytes.extend_from_slice(&(arch_key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(arch_key.as_bytes());
        bytes.extend_from_slice(&8u32.to_le_bytes()); // string tag
        let arch_val = "qwen3";
        bytes.extend_from_slice(&(arch_val.len() as u64).to_le_bytes());
        bytes.extend_from_slice(arch_val.as_bytes());
        bytes
    }

    fn fixture() -> (Arc<dyn Fs>, String, PathBuf) {
        let fs = InMemoryFs::new();
        let gguf_path = PathBuf::from("/cfg/demo.gguf");
        fs.insert(&gguf_path, synth_gguf_bytes());
        let path = PathBuf::from("/cfg/ananke.toml");
        let toml = format!(
            r#"
[daemon]
management_listen = "127.0.0.1:0"

[openai_api]
listen = "127.0.0.1:0"

[[service]]
name = "demo"
template = "llama-cpp"
model = "{model}"
port = 11435
devices.placement = "cpu-only"
devices.placement_override = {{ cpu = 100 }}
lifecycle = "on_demand"
"#,
            model = gguf_path.display()
        );
        fs.write(&path, toml.as_bytes()).unwrap();
        (Arc::new(fs), toml, path)
    }

    #[tokio::test]
    async fn apply_rejects_stale_if_match() {
        let (fs, toml, path) = fixture();
        let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
            .await
            .unwrap();
        let result = manager.apply(toml, "wrong-hash".to_string()).await;
        assert!(matches!(result, Err(ApplyError::HashMismatch { .. })));
    }

    #[tokio::test]
    async fn apply_writes_and_reloads_on_valid_input() {
        let (fs, toml, path) = fixture();
        let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
            .await
            .unwrap();
        let (_current, hash) = manager.raw();
        let new_toml = toml.replace("\"demo\"", "\"demo2\"");
        let result = manager.apply(new_toml.clone(), hash).await;
        assert!(matches!(result, Ok(())));
        let (raw_after, _) = manager.raw();
        assert_eq!(raw_after, new_toml);
        let eff = manager.effective();
        assert_eq!(eff.services[0].name.as_str(), "demo2");
    }

    /// Each case is the services before and after an edit, as `name` or
    /// `name<migrate_from`, and the renames that the edit brings about.
    #[tokio::test]
    async fn a_reload_brings_the_renames_that_are_new() {
        for (before, after, want) in [
            ("a", "b<a", "a>b"),
            // Declared before, so not new.
            ("b<a", "b<a c", ""),
            ("c<a a<b", "c<a a<b d", ""),
            // Declared before, but the old name has changed hands since: a
            // second promotion, and a service that leaves the old name free.
            ("c<a a<b b", "c<a a<b", "a>c b>a"),
            ("b<a a", "b<a", "a>b"),
            // A promotion, and back. `b<a` could also be a correction of `c<a`,
            // so what was `c` counts as both.
            ("a b", "c<a a<b", "a>c b>a"),
            ("c<a a<b", "a<c b<a", "a>b c>a c>b"),
            // Taken back, or corrected, without naming the service in between.
            ("b<a", "a", "b>a"),
            ("b<a", "c<a", "a>c b>c"),
            ("b<a a", "c<a a", "a>c b>c"),
            ("c<a a<b", "a b", "a>b c>a"),
            // The second of two renames, back to the first.
            ("c<b", "b<a", "a>b c>b"),
            // Nothing is taken back by tidying up, or by a removal.
            ("b<a", "b", ""),
            ("c<a a<b", "c a", ""),
            ("b<a a", "a", ""),
            // A new service that takes a free name is no rename either.
            ("b<a", "b<a a", ""),
        ] {
            let (fs, toml, path) = fixture();
            let (head, service) = toml.split_once("[[service]]").unwrap();
            let config = |services: &str| {
                services
                    .split_whitespace()
                    .enumerate()
                    .fold(head.to_string(), |toml, (i, s)| {
                        let (name, old) = s.split_once('<').unwrap_or((s, ""));
                        let mut service = service
                            .replace("demo\"", &format!("{name}\""))
                            .replace("11435", &(11_435 + i).to_string());
                        if !old.is_empty() {
                            service += &format!("migrate_from = \"{old}\"\n");
                        }
                        format!("{toml}[[service]]{service}")
                    })
            };
            fs.write(&path, config(before).as_bytes()).unwrap();
            let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
                .await
                .unwrap();
            manager.take_renames();

            let (_, hash) = manager.raw();
            let result = manager.apply(config(after), hash).await;
            assert!(matches!(result, Ok(())), "{result:?}");
            let renames: Vec<_> = manager
                .take_renames()
                .iter()
                .map(|m| format!("{}>{}", m.old_name, m.new_name))
                .collect();
            assert_eq!(renames.join(" "), want, "{before} to {after}");
            assert!(manager.take_renames().is_empty(), "each is taken once");
        }
    }

    /// A service added under a name that is already an alias would make that
    /// name ambiguous, so the config in force stays.
    #[tokio::test]
    async fn apply_rejects_a_service_named_like_an_alias() {
        let (fs, toml, path) = fixture();
        let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
            .await
            .unwrap();
        let aliased = format!("{toml}[[service.alias]]\nname = \"agent\"\n");
        let (_, hash) = manager.raw();
        assert!(manager.apply(aliased.clone(), hash).await.is_ok());

        let (_, service) = toml.split_once("[[service]]").unwrap();
        let service = service
            .replace("demo\"", "agent\"")
            .replace("11435", "11436");
        let (_, hash) = manager.raw();
        let result = manager
            .apply(format!("{aliased}[[service]]{service}"), hash)
            .await;
        assert!(matches!(result, Err(ApplyError::Invalid(_))));
        let eff = manager.effective();
        let target = eff.resolve_model("agent").unwrap();
        assert_eq!(target.service.name, "demo");
    }

    /// A rename hands the old name's history to the new one. Everything that
    /// the service says of itself, or takes from its base, stays with it, and
    /// clients can go on using the old name as an alias.
    #[tokio::test]
    async fn a_renamed_service_keeps_what_it_declares_and_inherits() {
        let base = r#"
[[service]]
name = "base"
template = "command"
command = ["/bin/true"]
port = 11435
allocation = { mode = "static", reserve_gb = 1 }
openai_proxy = { upstream_model = "m" }
group = "Runtime / Long context"
listed = false
max_input_tokens = 114688
max_tokens = 16384
"#;
        let child = |name: &str, more: &str| {
            format!(
                "{base}\n[[service]]\nname = \"{name}\"\nextends = \"base\"\n\
                 template = \"command\"\nport = 11436\nmax_tokens = 4096\n{more}"
            )
        };
        let (fs, _, path) = fixture();
        fs.write(&path, child("old", "").as_bytes()).unwrap();
        let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
            .await
            .unwrap();
        assert!(manager.take_renames().is_empty());

        let renamed = child(
            "new",
            "migrate_from = \"old\"\n[[service.alias]]\nname = \"old\"\n",
        );
        let (_, hash) = manager.raw();
        let result = manager.apply(renamed, hash).await;
        assert!(matches!(result, Ok(())), "{result:?}");

        let renames = manager.take_renames();
        assert_eq!(renames.len(), 1);
        assert_eq!(
            (&*renames[0].old_name, &*renames[0].new_name),
            ("old", "new")
        );
        let eff = manager.effective();
        for name in ["old", "new"] {
            let target = eff.resolve_model(name).unwrap();
            assert_eq!(target.alias.is_some(), name == "old");
            let service = target.service;
            assert_eq!(service.name, "new");
            assert_eq!(service.group.as_deref(), Some("Runtime/Long context"));
            assert!(!service.listed);
            let limits = service.context_limits();
            assert_eq!(limits.max_input_tokens.map(u32::from), Some(114_688));
            assert_eq!(limits.max_tokens.map(u32::from), Some(4_096));
        }
        assert!(
            eff.resolve_model("base")
                .unwrap()
                .service
                .aliases
                .is_empty()
        );
    }

    #[tokio::test]
    async fn apply_rejects_invalid_toml() {
        let (fs, _toml, path) = fixture();
        let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs)
            .await
            .unwrap();
        let (_, hash) = manager.raw();
        let bad = "this is not toml";
        let result = manager.apply(bad.to_string(), hash).await;
        assert!(matches!(result, Err(ApplyError::Invalid(_))));
    }
}
