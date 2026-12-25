//! Which private port each service gets as the config changes.

use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

use ananke_config::manager::{ApplyError, ConfigManager};
use ananke_events::EventBus;
use ananke_fs::{Fs, InMemoryFs, SeekRead};
use parking_lot::Mutex;
use pretty_assertions::assert_eq;

const FIRST: u16 = 50_000;

/// A config of command services, each written as `name`, `name=3` with a fixed
/// private port, or `name<old` with a `migrate_from`. `range` and the ports
/// count from [`FIRST`].
fn toml(range: (u16, u16), services: &str) -> String {
    let head = format!(
        "[daemon]\nprivate_port_start = {}\nprivate_port_end = {}\n",
        FIRST + range.0,
        FIRST + range.1
    );
    services.split_whitespace().fold(head, |toml, service| {
        let (name, more) = if let Some((name, port)) = service.split_once('=') {
            let port = FIRST + port.parse::<u16>().unwrap();
            (name, format!("private_port = {port}\n"))
        } else if let Some((name, old)) = service.split_once('<') {
            (name, format!("migrate_from = \"{old}\"\n"))
        } else {
            (service, String::new())
        };
        let port = 11_000 + u16::from(name.as_bytes()[0]);
        format!(
            "{toml}[[service]]\nname = \"{name}\"\nport = {port}\ntemplate = \"command\"\n\
             command = [\"child\", \"${{port}}\"]\n\
             allocation = {{ mode = \"static\", reserve_gb = 1 }}\n{more}"
        )
    })
}

async fn boot(range: (u16, u16), services: &str) -> Arc<ConfigManager> {
    let path = PathBuf::from("/cfg/ananke.toml");
    let fs = InMemoryFs::new();
    fs.write(Path::new(&path), toml(range, services).as_bytes())
        .unwrap();
    ConfigManager::open_with_fs(path, EventBus::new(), Arc::new(fs))
        .await
        .unwrap()
}

async fn reload(manager: &Arc<ConfigManager>, range: (u16, u16), services: &str) {
    let (_, hash) = manager.raw();
    let result = manager.apply(toml(range, services), hash).await;
    assert!(result.is_ok(), "{services}: {result:?}");
}

/// Apply a config that has to be rejected, check that this changes nothing, and
/// return the reason.
async fn rejected(manager: &Arc<ConfigManager>, range: (u16, u16), services: &str) -> String {
    let before = (manager.raw(), ports(manager));
    let (_, hash) = manager.raw();
    let result = manager.apply(toml(range, services), hash).await;
    let Err(ApplyError::Invalid(errors)) = result else {
        panic!("{services}: {result:?}");
    };
    assert_eq!((manager.raw(), ports(manager)), before);
    assert!(manager.take_renames().is_empty());
    errors[0].message.clone()
}

/// The ports in the config in force, such as `a0 b1`.
fn ports(manager: &ConfigManager) -> String {
    let config = manager.effective();
    let ports = config
        .services
        .iter()
        .map(|s| format!("{}{}", s.name, s.private_port - FIRST));
    ports.collect::<Vec<_>>().join(" ")
}

#[tokio::test]
async fn a_boot_assigns_ports_in_order_around_the_fixed_ones() {
    for (services, want) in [
        ("a b c", "a0 b1 c2"),
        ("a b=7 c", "a0 b7 c1"),
        ("a b c=1", "a0 b2 c1"),
        ("a b=30 c=30", "a0 b30 c30"),
    ] {
        assert_eq!(ports(&*boot((0, 9), services).await), want);
    }
}

#[tokio::test]
async fn a_reload_keeps_the_ports_of_the_services_that_stay() {
    for (before, after, want) in [
        ("b c", "a b c", "a2 b0 c1"),
        ("a b c", "b c", "b1 c2"),
        // The port of a service that is removed is not free yet.
        ("a b", "b c", "b1 c2"),
        ("a b", "b c<a", "b1 c2"),
        // Fixing a port, and no longer fixing it.
        ("a b", "a=0 b", "a0 b1"),
        ("a b", "a=5 b c", "a5 b1 c2"),
        ("a=5 b", "a b", "a1 b0"),
        ("a b", "b c=0", "b1 c0"),
        ("a b", "a=5 b c=0", "a5 b1 c0"),
        // A fixed port is the operator's choice, so an assigned one gives way.
        ("a b", "a b c=1", "a0 b2 c1"),
        ("a b", "a=1 b", "a1 b2"),
        ("a b", "a=1 b=1", "a1 b1"),
        ("a=5 b=6", "a=6 b=5", "a6 b5"),
    ] {
        let manager = boot((0, 9), before).await;
        reload(&manager, (0, 9), after).await;
        assert_eq!(ports(&manager), want, "{before} to {after}");
    }
}

#[tokio::test]
async fn a_port_is_free_again_once_nothing_runs_on_it() {
    let manager = boot((0, 9), "a b").await;
    let hold = manager.hold_port("a".into(), FIRST).unwrap();
    reload(&manager, (0, 9), "b").await;
    reload(&manager, (0, 9), "b c").await;
    assert_eq!(ports(&manager), "b1 c2", "a is still stopping");
    drop(hold);
    reload(&manager, (0, 9), "b c d").await;
    assert_eq!(ports(&manager), "b1 c2 d0");
}

/// A service keeps running where it is after its port changes in the config.
#[tokio::test]
async fn a_port_that_a_service_has_yet_to_leave_is_avoided() {
    let manager = boot((0, 9), "a b").await;
    let hold = manager.hold_port("a".into(), FIRST).unwrap();
    reload(&manager, (0, 9), "a=5 b").await;
    assert_eq!(manager.child_port("a"), Some(FIRST));
    reload(&manager, (0, 9), "a=5 b c").await;
    assert_eq!(ports(&manager), "a5 b1 c2");
    drop(hold);
    assert_eq!(manager.child_port("a"), None);
}

/// The config does not decide it: `b` may be told to use the port that `a` is on.
#[tokio::test]
async fn a_port_has_one_child_at_a_time() {
    let manager = boot((0, 9), "a=3 b=3").await;
    let hold = manager.hold_port("a".into(), FIRST + 3).unwrap();
    let refused = manager.hold_port("b".into(), FIRST + 3).err().unwrap();
    assert_eq!(
        refused.to_string(),
        "private port 50003 is in use by service a"
    );
    assert_eq!(manager.child_port("b"), None);
    drop(hold);
    let _hold = manager.hold_port("b".into(), FIRST + 3).unwrap();
    assert_eq!(manager.child_port("b"), Some(FIRST + 3));
}

/// A service that is removed and added back can have an old child and a new one.
#[tokio::test]
async fn a_hold_ends_with_its_own_child() {
    let manager = boot((0, 9), "a").await;
    let old = manager.hold_port("a".into(), FIRST).unwrap();
    let new = manager.hold_port("a".into(), FIRST + 1).unwrap();
    assert_eq!(manager.child_port("a"), Some(FIRST + 1));
    drop(old);
    assert_eq!(manager.child_port("a"), Some(FIRST + 1));
    assert!(manager.hold_port("b".into(), FIRST + 1).is_err());
    drop(new);
    assert_eq!(manager.child_port("a"), None);
}

#[tokio::test]
async fn a_new_range_moves_only_the_services_outside_it() {
    let manager = boot((0, 9), "a b c").await;
    let hold = manager.hold_port("a".into(), FIRST).unwrap();
    reload(&manager, (2, 9), "a b c").await;
    assert_eq!(ports(&manager), "a3 b4 c2");
    assert_eq!(manager.child_port("a"), Some(FIRST));

    // The old range is back, but one of its ports is still in use.
    reload(&manager, (0, 9), "a b c d").await;
    assert_eq!(ports(&manager), "a3 b4 c2 d1");
    drop(hold);
    reload(&manager, (0, 9), "a b c d e").await;
    assert_eq!(ports(&manager), "a3 b4 c2 d1 e0");
}

/// Without a spare port, a new service gets the one that an old service leaves.
#[tokio::test]
async fn a_full_range_only_has_to_fit_the_new_config() {
    let manager = boot((0, 1), "a b").await;
    let _hold = manager.hold_port("a".into(), FIRST).unwrap();
    let reason = rejected(&manager, (0, 1), "a b c").await;
    assert!(reason.contains("exhausted (2 slots)"), "{reason}");
    reload(&manager, (0, 1), "b c<a").await;
    assert_eq!(ports(&manager), "b1 c0");
}

#[tokio::test]
async fn validation_changes_nothing() {
    let manager = boot((0, 2), "a b").await;
    let before = manager.raw();
    assert!(manager.validate(&toml((0, 2), "a b c")).is_ok());
    assert!(manager.validate(&toml((0, 2), "a b c d")).is_err());
    assert_eq!((manager.raw(), &*ports(&manager)), (before, "a0 b1"));
    reload(&manager, (0, 2), "a b d").await;
    assert_eq!(ports(&manager), "a0 b1 d2");
}

/// A filesystem that calls `on_model` whenever a model is about to be read,
/// which is what takes a reload long enough for something else to happen.
struct SlowModels {
    files: InMemoryFs,
    on_model: Mutex<Box<dyn FnMut() -> io::Result<()> + Send>>,
}

impl Fs for SlowModels {
    fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.files.read(path)
    }

    fn open(&self, path: &Path) -> io::Result<Box<dyn SeekRead>> {
        (self.on_model.lock())()?;
        self.files.open(path)
    }

    fn write(&self, path: &Path, bytes: &[u8]) -> io::Result<()> {
        self.files.write(path, bytes)
    }

    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.files.rename(from, to)
    }

    fn remove_file(&self, path: &Path) -> io::Result<()> {
        self.files.remove_file(path)
    }

    fn exists(&self, path: &Path) -> bool {
        self.files.exists(path)
    }

    fn writable(&self, path: &Path) -> bool {
        self.files.writable(path)
    }
}

/// As [`boot`], with one llama-cpp service besides `services`. The caller adds
/// [`LLAMA_CPP`] to the configs that it applies.
async fn boot_with_model(services: &str) -> (Arc<ConfigManager>, Arc<SlowModels>) {
    let path = PathBuf::from("/cfg/ananke.toml");
    let mut model = b"GGUF\x03\0\0\0".to_vec();
    model.extend(0u64.to_le_bytes()); // Tensors.
    model.extend(1u64.to_le_bytes()); // Metadata entries.
    let string = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    model.extend(string("general.architecture"));
    model.extend(8u32.to_le_bytes()); // The value is a string.
    model.extend(string("qwen3"));
    let config = toml((0, 9), services) + LLAMA_CPP;
    let fs = Arc::new(SlowModels {
        files: InMemoryFs::new().with("/m.gguf", model).with(&path, config),
        on_model: Mutex::new(Box::new(|| Ok(()))),
    });
    let manager = ConfigManager::open_with_fs(path, EventBus::new(), fs.clone());
    (manager.await.unwrap(), fs)
}

const LLAMA_CPP: &str = "[[service]]\nname = \"z\"\nport = 12000\ntemplate = \"llama-cpp\"\n\
    model = \"/m.gguf\"\ndevices.placement = \"cpu-only\"\n";

/// What an edit is checked against can change while it is applied. If it is then
/// no longer good, the caller has to hear about it, and the file stays.
#[tokio::test]
async fn an_edit_is_either_in_force_or_refused() {
    let (manager, fs) = boot_with_model("a").await;
    for good_reads in 0..3 {
        let (before, hash) = manager.raw();
        let mut left = good_reads;
        *fs.on_model.lock() = Box::new(move || {
            left -= 1;
            if left < 0 {
                return Err(io::Error::other("the model is being replaced"));
            }
            Ok(())
        });
        let edited = toml(
            (0, 9),
            &format!("a {}", ["b", "c", "d"][good_reads as usize]),
        );
        let result = manager.apply(edited + LLAMA_CPP, hash).await;
        let on_disk = fs.files.read_to_string(manager.path()).unwrap();
        assert_eq!(manager.raw().0, on_disk, "after {good_reads} good reads");
        assert_eq!(result.is_ok(), on_disk != before, "{result:?}");
    }
}

/// `a` starts on the port that it is about to lose, after the reload has looked
/// at which ports are in use.
#[tokio::test]
async fn a_port_that_is_taken_during_a_reload_is_not_given_away() {
    let (manager, fs) = boot_with_model("a=0").await;
    let holds = Arc::new(Mutex::new(Vec::new()));
    let started = (Arc::downgrade(&manager), holds.clone());
    *fs.on_model.lock() = Box::new(move || {
        let manager = started.0.upgrade().unwrap();
        if started.1.lock().is_empty() {
            started.1.lock().push(manager.hold_port("a".into(), FIRST));
        }
        Ok(())
    });
    let (_, hash) = manager.raw();
    let result = manager.apply(toml((0, 9), "a=5 b") + LLAMA_CPP, hash).await;
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(holds.lock().len(), 1);
    assert_eq!(ports(&manager), "a5 b2 z1");
}
