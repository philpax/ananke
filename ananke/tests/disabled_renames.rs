//! Integration test: no sequence of declared renames brings a service that the
//! operator disabled up enabled, whether the config changes under a running
//! daemon or while it is stopped, nor does a restart afterwards.
#![cfg(feature = "test-fakes")]

mod common;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use ananke::{
    config::{load_config_from_str, manager::ConfigManager},
    daemon::{app_state::AppState, apply_renames},
    supervise::{
        EnsureSource,
        provision::provision_service,
        reconciler,
        registry::SupervisorRegistry,
        state::{DisableReason, ServiceState},
    },
};
use ananke_db::Database;
use ananke_events::EventBus;
use ananke_placement::DrainReason;
use ananke_system::{FakeProcessState, Fs, InMemoryFs};
use common::{TestHarness, build_harness};

/// One service of a config: its name, its `migrate_from`, and which service it
/// really is. The last is the command it runs, so a rename keeps it.
type Service = (&'static str, Option<&'static str>, &'static str);

struct Scenario {
    title: &'static str,
    /// The config at each step.
    configs: &'static [&'static [Service]],
    /// The last edit takes a rename back without a `migrate_from` that names
    /// the service as it is now called. A running daemon knows the config
    /// before the edit and sees that. One that was stopped cannot, and takes
    /// the service for a new one.
    undeclared: bool,
    /// Where a disable reaches further than it should: the disabled service,
    /// and the name of another that is disabled with it. All come from a name
    /// that changed hands. A running daemon cannot give the name's supervisor
    /// a new history, and a `migrate_from` that has been applied looks the same
    /// at boot as one that has not.
    overreach: &'static [(&'static str, &'static str)],
}

const PATH: &str = "/cfg/ananke.toml";

fn toml(services: &[Service]) -> String {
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
struct Daemon {
    state: AppState,
    stop: tokio::sync::watch::Sender<bool>,
    reconciler: tokio::task::JoinHandle<()>,
}

impl Daemon {
    /// The steps of `daemon::run` that concern services.
    async fn boot(h: &TestHarness, services: &[Service]) -> Self {
        let fs = InMemoryFs::new();
        fs.write(&PathBuf::from(PATH), toml(services).as_bytes())
            .unwrap();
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

    async fn reload(&self, services: &[Service]) {
        let (_, hash) = self.state.config.raw();
        self.state.config.apply(toml(services), hash).await.unwrap();
        settle().await;
    }

    async fn shut_down(self) {
        self.stop.send(true).unwrap();
        self.reconciler.await.unwrap();
        for (_, handle) in self.state.registry.all() {
            handle.shutdown().await;
        }
        settle().await;
    }

    async fn request(&self, name: &str) {
        let handle = self.state.registry.get(name).unwrap();
        // A supervisor that is draining answers only afterwards.
        let request = handle.ensure(EnsureSource::UserRequest);
        _ = tokio::time::timeout(Duration::from_millis(10), request).await;
    }

    async fn request_all(&self) {
        for name in self.state.registry.names() {
            self.request(&name).await;
        }
    }

    /// Stop without shutting anything down.
    async fn crash(self) {
        self.reconciler.abort();
        _ = self.reconciler.await;
    }

    fn is_disabled(&self, name: &str) -> bool {
        let handle = self.state.registry.get(name).expect("a configured service");
        handle.peek_state()
            == ServiceState::Disabled {
                reason: DisableReason::UserDisabled,
            }
    }
}

/// Virtual time for the daemon to finish what it is doing.
async fn settle() {
    tokio::time::sleep(Duration::from_secs(20)).await;
}

const SCENARIOS: &[Scenario] = &[
    Scenario {
        title: "rename",
        undeclared: false,
        overreach: &[],
        configs: &[&[("old", None, "A")], &[("new", Some("old"), "A")]],
    },
    Scenario {
        title: "rename twice",
        undeclared: false,
        overreach: &[],
        configs: &[
            &[("old", None, "A")],
            &[("mid", Some("old"), "A")],
            &[("new", Some("mid"), "A")],
        ],
    },
    Scenario {
        title: "rename, giving the old name to a new service",
        undeclared: false,
        overreach: &[("A", "chat"), ("B", "chat-old")],
        configs: &[
            &[("chat", None, "A")],
            &[("chat-old", Some("chat"), "A"), ("chat", None, "B")],
        ],
    },
    Scenario {
        title: "remove the service that reused an old name",
        undeclared: false,
        overreach: &[("A", "chat"), ("B", "chat-old")],
        configs: &[
            &[("chat", None, "A")],
            &[("chat-old", Some("chat"), "A"), ("chat", None, "B")],
            &[("chat-old", Some("chat"), "A")],
        ],
    },
    Scenario {
        title: "promote",
        undeclared: false,
        overreach: &[("A", "chat"), ("B", "chat-old")],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
        ],
    },
    Scenario {
        title: "promote twice",
        undeclared: false,
        overreach: &[
            ("A", "chat-new"),
            ("A", "chat-old"),
            ("A", "chat"),
            ("B", "chat-new"),
            ("B", "chat"),
            ("C", "chat-old"),
        ],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
            &[
                ("chat-old", None, "A"),
                ("chat", None, "B"),
                ("chat-new", None, "C"),
            ],
            &[
                ("chat-old", Some("chat"), "B"),
                ("chat", Some("chat-new"), "C"),
            ],
        ],
    },
    Scenario {
        title: "promote twice, keeping migrate_from",
        undeclared: false,
        overreach: &[
            ("A", "chat"),
            ("A", "chat-old"),
            ("B", "chat"),
            ("B", "chat-new"),
            ("B", "chat-old"),
            ("C", "chat-old"),
        ],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
                ("chat-new", None, "C"),
            ],
            &[
                ("chat-old", Some("chat"), "B"),
                ("chat", Some("chat-new"), "C"),
            ],
        ],
    },
    Scenario {
        title: "undo the second of two renames",
        undeclared: true,
        overreach: &[],
        configs: &[
            &[("old", None, "A")],
            &[("mid", Some("old"), "A")],
            &[("new", Some("mid"), "A")],
            &[("mid", Some("old"), "A")],
        ],
    },
    Scenario {
        title: "remove the service that reused an old name, and put it back",
        undeclared: false,
        overreach: &[("A", "chat"), ("B", "chat-old")],
        configs: &[
            &[("chat", None, "A")],
            &[("chat-old", Some("chat"), "A"), ("chat", None, "B")],
            &[("chat-old", Some("chat"), "A")],
            &[("chat-old", Some("chat"), "A"), ("chat", None, "B")],
        ],
    },
    Scenario {
        title: "swap",
        undeclared: false,
        overreach: &[("A", "a"), ("B", "b")],
        configs: &[
            &[("a", None, "A"), ("b", None, "B")],
            &[("tmp", Some("a"), "A"), ("a", Some("b"), "B")],
            &[("b", Some("tmp"), "A"), ("a", None, "B")],
        ],
    },
    Scenario {
        title: "swap, keeping migrate_from",
        undeclared: false,
        overreach: &[("A", "a"), ("B", "b")],
        configs: &[
            &[("a", None, "A"), ("b", None, "B")],
            &[("tmp", Some("a"), "A"), ("a", Some("b"), "B")],
            &[("b", Some("tmp"), "A"), ("a", Some("b"), "B")],
        ],
    },
    Scenario {
        title: "rename back",
        undeclared: false,
        overreach: &[],
        configs: &[
            &[("old", None, "A")],
            &[("new", Some("old"), "A")],
            &[("old", Some("new"), "A")],
        ],
    },
    Scenario {
        title: "undo a rename",
        undeclared: true,
        overreach: &[],
        configs: &[
            &[("old", None, "A")],
            &[("new", Some("old"), "A")],
            &[("old", None, "A")],
        ],
    },
    Scenario {
        title: "correct the new name",
        undeclared: true,
        overreach: &[],
        configs: &[
            &[("old", None, "A")],
            &[("nwe", Some("old"), "A")],
            &[("new", Some("old"), "A")],
        ],
    },
    Scenario {
        title: "correct the new name after the old one is reused",
        undeclared: true,
        overreach: &[("A", "chat"), ("B", "chat-prev")],
        configs: &[
            &[("chat", None, "A")],
            &[("chat-old", Some("chat"), "A"), ("chat", None, "B")],
            &[("chat-prev", Some("chat"), "A"), ("chat", None, "B")],
        ],
    },
    Scenario {
        title: "undo a promotion",
        undeclared: true,
        overreach: &[("A", "chat-new"), ("A", "chat"), ("B", "chat")],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
            &[("chat", None, "A"), ("chat-new", None, "B")],
        ],
    },
    Scenario {
        title: "demote",
        undeclared: false,
        overreach: &[("A", "chat-new"), ("A", "chat"), ("B", "chat")],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
            &[
                ("chat", Some("chat-old"), "A"),
                ("chat-new", Some("chat"), "B"),
            ],
        ],
    },
    Scenario {
        title: "split",
        undeclared: false,
        overreach: &[],
        configs: &[
            &[("chat", None, "A")],
            &[("one", Some("chat"), "A"), ("two", Some("chat"), "A")],
        ],
    },
    Scenario {
        title: "drop migrate_from",
        undeclared: false,
        overreach: &[("A", "chat")],
        configs: &[
            &[("chat", None, "A"), ("chat-new", None, "B")],
            &[
                ("chat-old", Some("chat"), "A"),
                ("chat", Some("chat-new"), "B"),
            ],
            &[("chat-old", None, "A"), ("chat", None, "B")],
        ],
    },
];

/// What a run saw: services that came up although they are disabled, and pairs
/// of a disabled service and the name of another that is disabled with it.
#[derive(Default)]
struct Seen {
    enabled: BTreeSet<String>,
    overreach: BTreeSet<(&'static str, &'static str)>,
}

/// Go through `scenario`, disabling whatever runs `disabled` once the config
/// of step `disable_at` is live, and restart twice at the end.
/// `stopped` has a bit for each edit that is made while the daemon is down.
async fn run(
    scenario: &Scenario,
    disabled: &'static str,
    disable_at: usize,
    stopped: u32,
    seen: &mut Seen,
) {
    let h = build_harness(vec![]).await;
    let mut daemon = Daemon::boot(&h, scenario.configs[0]).await;
    let last = scenario.configs.len() - 1;
    let mut spawned_before = 0;
    for step in 0..=last + 2 {
        let config = scenario.configs[step.min(last)];
        if step > last || (step > 0 && stopped & (1 << (step - 1)) != 0) {
            daemon.shut_down().await;
            daemon = Daemon::boot(&h, config).await;
        } else if step > 0 {
            daemon.reload(config).await;
        }
        if step == disable_at {
            for (name, ..) in config.iter().filter(|s| s.2 == disabled) {
                daemon.state.registry.get(name).unwrap().disable().await;
            }
            settle().await;
            spawned_before = h.process_spawner.children().len();
        }
        if step < disable_at {
            continue;
        }
        let run = format!("{disabled} disabled at {disable_at}, stopped {stopped:b}, step {step}");
        for (name, _, command) in config {
            match (*command == disabled, daemon.is_disabled(name)) {
                (true, false) => _ = seen.enabled.insert(format!("{run}: {name}")),
                (false, true) => _ = seen.overreach.insert((disabled, name)),
                _ => {}
            }
        }
        // An edit leaves a running process be, so only new ones count.
        let children = h.process_spawner.children();
        if children[spawned_before..]
            .iter()
            .any(|c| c.binary == disabled)
        {
            seen.enabled.insert(format!("{run}: started"));
        }
    }
    daemon.shut_down().await;
    h.cleanup().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn renames_never_bring_a_disabled_service_up_enabled() {
    for scenario in SCENARIOS {
        let edits = scenario.configs.len() - 1;
        let mut seen = Seen::default();
        for stopped in 0..1 << edits {
            let last_edit_stopped = stopped & (1 << (edits - 1)) != 0;
            if scenario.undeclared && last_edit_stopped {
                continue;
            }
            for (step, config) in scenario.configs.iter().enumerate() {
                let commands: BTreeSet<_> = config.iter().map(|s| s.2).collect();
                for disabled in commands {
                    run(scenario, disabled, step, stopped, &mut seen).await;
                }
            }
        }
        assert!(
            seen.enabled.is_empty(),
            "{}: {:#?}",
            scenario.title,
            seen.enabled
        );
        assert_eq!(
            seen.overreach,
            scenario.overreach.iter().copied().collect(),
            "{}",
            scenario.title
        );
    }
}

/// Have `daemon` pick up `services` while the child of a service that they no
/// longer include takes its time to stop.
async fn reload_with_a_slow_drain(h: &TestHarness, daemon: &Daemon, services: &[Service]) {
    let (_, hash) = daemon.state.config.raw();
    let config = &daemon.state.config;
    config.apply(toml(services), hash).await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;
    let slow = h.process_spawner.children();
    let slow = slow.iter().find(|c| c.binary == "SLOW").unwrap();
    assert_eq!(slow.state, FakeProcessState::Running);
}

/// A request during the drain would otherwise start the promoted service.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_live_service_is_disabled_before_other_services_drain() {
    let h = build_harness(vec![]).await;
    h.process_spawner.set_ignore_sigterm(true);
    let before = [
        ("chat", None, "A"),
        ("chat-new", None, "B"),
        ("slow", None, "SLOW"),
    ];
    let daemon = Daemon::boot(&h, &before).await;
    for name in ["chat-new", "chat"] {
        let handle = daemon.state.registry.get(name).unwrap();
        handle.disable().await;
    }
    daemon.state.registry.get("chat").unwrap().enable().await;
    let spawned_before = h.process_spawner.children().len();

    let promoted = [
        ("chat-old", Some("chat"), "A"),
        ("chat", Some("chat-new"), "B"),
    ];
    reload_with_a_slow_drain(&h, &daemon, &promoted).await;
    daemon.request("chat").await;
    assert!(daemon.is_disabled("chat"));
    assert_eq!(h.process_spawner.children().len(), spawned_before);

    settle().await;
    daemon.shut_down().await;
    h.cleanup().await;
}

/// The first case is a rename that only the daemon that stops knows of. In the
/// second, the next boot applies renames whose disables are carried already.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_daemon_that_stops_during_a_drain_loses_no_disable() {
    let cases: [([Service; 3], &str, &[Service], &str); 2] = [
        (
            [
                ("new", Some("old"), "A"),
                ("other", None, "B"),
                ("slow", None, "SLOW"),
            ],
            "new",
            &[("old", None, "A"), ("other", None, "B")],
            "old",
        ),
        (
            [("c", None, "B"), ("d", None, "A"), ("slow", None, "SLOW")],
            "c",
            &[("d", Some("c"), "B"), ("a", Some("d"), "A")],
            "d",
        ),
    ];
    for (before, disabled, after, renamed) in cases {
        let h = build_harness(vec![]).await;
        h.process_spawner.set_ignore_sigterm(true);
        let daemon = Daemon::boot(&h, &before).await;
        daemon.state.registry.get(disabled).unwrap().disable().await;
        reload_with_a_slow_drain(&h, &daemon, after).await;
        daemon.crash().await;

        let daemon = Daemon::boot(&h, after).await;
        assert!(daemon.is_disabled(renamed), "{renamed}");
        daemon.shut_down().await;
        h.cleanup().await;
    }
}

/// A rename whose disable could not be stored is tried again on the next reload.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rename_that_failed_to_carry_its_disable_is_not_forgotten() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("failed_carry.sqlite");
    _ = std::fs::remove_file(&path);
    let mut h = build_harness(vec![]).await;
    h.state.db = Database::open(&path).await.unwrap();
    let daemon = Daemon::boot(&h, &[("new", Some("old"), "A")]).await;
    daemon.state.registry.get("new").unwrap().disable().await;

    let sql = rusqlite::Connection::open(&path).unwrap();
    sql.execute_batch("ALTER TABLE disabled_services RENAME TO away")
        .unwrap();
    daemon.reload(&[("old", None, "A")]).await;
    sql.execute_batch("ALTER TABLE away RENAME TO disabled_services")
        .unwrap();
    let after = [("old", None, "A"), ("other", None, "B")];
    daemon.reload(&after).await;
    daemon.shut_down().await;

    let daemon = Daemon::boot(&h, &after).await;
    assert!(daemon.is_disabled("old"));
    daemon.shut_down().await;
    h.cleanup().await;
}

/// A service in the config of the random test.
#[derive(Debug, Clone, PartialEq)]
struct Entry {
    name: &'static str,
    migrate_from: Option<&'static str>,
    command: &'static str,
}

/// Few names, so that they are reused all the time.
const NAMES: [&str; 5] = ["a", "b", "c", "d", "e"];

/// As many different services as a sequence can use.
const COMMANDS: [&str; 20] = [
    "S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
    "S15", "S16", "S17", "S18", "S19",
];

const SEQUENCES: u64 = 250;

/// An xorshift generator, so that a seed always gives the same sequence.
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as usize % n
    }

    fn percent(&mut self, p: usize) -> bool {
        self.below(100) < p
    }
}

/// What really happened, for the daemon to be compared with.
struct Truth {
    config: Vec<Entry>,
    /// The config before the last edit, if the running daemon saw that edit.
    before: Option<Vec<Entry>>,
    /// Every service so far, with the name it had last.
    last_name: BTreeMap<&'static str, &'static str>,
    /// Each disabled service, with the number of processes spawned by then.
    disabled: BTreeMap<&'static str, usize>,
    log: String,
}

impl Truth {
    fn services(&self) -> Vec<Service> {
        services(&self.config)
    }

    fn edit(&mut self, next: Vec<Entry>, how: &str) {
        self.log += &format!("{how}: {:?}\n", services(&next));
        self.last_name
            .extend(next.iter().map(|e| (e.command, e.name)));
        self.before = Some(std::mem::replace(&mut self.config, next));
    }

    /// Enabling a name also ends the disable of a removed service that had it.
    fn enable(&mut self, enabled: &Entry) {
        self.disabled.retain(|command, _| {
            let configured = self.config.iter().any(|e| e.command == *command);
            *command != enabled.command
                && (configured || self.last_name.get(command) != Some(&enabled.name))
        });
    }

    /// An edit that says where each service that changes its name came from.
    /// One that keeps its name may keep an old `migrate_from` or drop it.
    fn declared_edit(&self, r: &mut Random) -> Vec<Entry> {
        let mut free = NAMES.to_vec();
        let mut next = Vec::new();
        let mut moving = Vec::new();
        for entry in &self.config {
            match r.below(100) {
                0..55 => {
                    free.retain(|name| *name != entry.name);
                    let migrate_from = entry.migrate_from.filter(|_| r.percent(75));
                    next.push(Entry {
                        migrate_from,
                        ..entry.clone()
                    });
                }
                55..90 => moving.push(entry),
                _ => {}
            }
        }
        for entry in moving {
            let name = free.remove(r.below(free.len()));
            let migrate_from = if name == entry.name {
                entry.migrate_from
            } else {
                Some(entry.name)
            };
            next.push(Entry {
                name,
                migrate_from,
                ..entry.clone()
            });
        }
        // A service that was removed can come back under the name it had.
        for (command, name) in &self.last_name {
            let removed = self.config.iter().all(|e| e.command != *command);
            if removed && free.contains(name) && r.percent(25) {
                free.retain(|n| n != name);
                next.push(Entry {
                    name,
                    migrate_from: None,
                    command,
                });
            }
        }
        let unused = COMMANDS.iter().filter(|c| !self.last_name.contains_key(*c));
        for command in unused {
            if free.is_empty() || !(next.is_empty() || r.percent(30)) {
                break;
            }
            let name = free.remove(r.below(free.len()));
            next.push(Entry {
                name,
                migrate_from: None,
                command,
            });
        }
        next
    }

    /// Give a renamed service another new name and leave its `migrate_from`.
    fn correction(&self, r: &mut Random) -> Option<Vec<Entry>> {
        let mut next = self.config.clone();
        let renamed = next.iter_mut().find(|e| e.migrate_from.is_some())?;
        renamed.name = NAMES[r.below(NAMES.len())];
        let taken = self.config.iter().any(|e| e.name == renamed.name);
        (!taken && renamed.migrate_from != Some(renamed.name)).then_some(next)
    }

    /// Whether going back to `before` looks like tidying up: a service gets
    /// back a name that is in use, and either the name that it gives up stays
    /// in use, or the other name's `migrate_from` does not change.
    fn looks_like_tidying(&self, before: &[Entry]) -> bool {
        before.iter().any(|b| {
            let renamed = |c: &&Entry| c.command == b.command && c.name != b.name;
            let Some(c) = self.config.iter().find(renamed) else {
                return false;
            };
            line(&self.config, b.name).is_some_and(|migrate_from| {
                migrate_from == b.migrate_from || line(before, c.name).is_some()
            })
        })
    }

    /// Whether `next` moves a service without a trace in the names and their
    /// `migrate_from`. Either it takes a name that was in use and still says
    /// the same about it, or it takes the name that its last one says it came
    /// from, which looks like adding a service there.
    fn moves_unnoticed(&self, next: &[Entry]) -> bool {
        next.iter().any(|n| {
            let renamed = |c: &&Entry| c.command == n.command && c.name != n.name;
            self.config.iter().find(renamed).is_some_and(|c| {
                says_nothing_new(&self.config, next, n.name)
                    || (c.migrate_from == Some(n.name)
                        && line(next, c.name) == Some(c.migrate_from))
            })
        })
    }
}

fn services(config: &[Entry]) -> Vec<Service> {
    config
        .iter()
        .map(|e| (e.name, e.migrate_from, e.command))
        .collect()
}

/// The `migrate_from` of `name`, if it is configured.
fn line(config: &[Entry], name: &str) -> Option<Option<&'static str>> {
    let entry = config.iter().find(|e| e.name == name)?;
    Some(entry.migrate_from)
}

/// Whether `next` says nothing new about where `name` comes from, all the way
/// back. Dropping `migrate_from` says nothing.
fn says_nothing_new(config: &[Entry], next: &[Entry], name: &str) -> bool {
    match (line(config, name), line(next, name)) {
        (None, None) | (Some(_), Some(None)) => true,
        (Some(was), Some(Some(old))) => was == Some(old) && says_nothing_new(config, next, old),
        _ => false,
    }
}

/// Edit a config at random, with a running daemon or a stopped one, disable and
/// enable services in between, and stop the daemon at bad moments. No service
/// that is really disabled may come up.
#[test]
fn random_edits_never_bring_a_disabled_service_up_enabled() {
    for seed in 1..=SEQUENCES {
        // A runtime each, because a daemon that crashed leaves its tasks behind.
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap()
            .block_on(random_sequence(seed));
    }
}

async fn random_sequence(seed: u64) {
    let mut r = Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut truth = Truth {
        config: Vec::new(),
        before: None,
        last_name: BTreeMap::new(),
        disabled: BTreeMap::new(),
        log: format!("seed {seed}\n"),
    };
    truth.edit(truth.declared_edit(&mut r), "boot");
    let h = build_harness(vec![]).await;
    let mut daemon = Daemon::boot(&h, &truth.services()).await;
    for _ in 0..2 + r.below(5) {
        operate_at_random(&h, &daemon, &mut truth, &mut r).await;

        let running = r.percent(70);
        h.process_spawner
            .set_ignore_sigterm(running && r.percent(50));
        let undo = truth
            .before
            .clone()
            .filter(|b| running && r.percent(35) && !truth.looks_like_tidying(b));
        let correction = if running && r.percent(20) {
            truth.correction(&mut r)
        } else {
            None
        };
        let next = undo
            .or(correction)
            .unwrap_or_else(|| truth.declared_edit(&mut r));
        let is_valid = load_config_from_str(&toml(&services(&next)), Path::new(PATH)).is_ok();
        if !is_valid || (running && truth.moves_unnoticed(&next)) {
            continue;
        }
        let mut restart = r.percent(25);
        if running {
            truth.edit(next, "reload");
            let (_, hash) = daemon.state.config.raw();
            let config = &daemon.state.config;
            config.apply(toml(&truth.services()), hash).await.unwrap();
            tokio::time::sleep(Duration::from_secs(1)).await;
            daemon.request_all().await;
            if r.percent(25) {
                truth.log += "crash\n";
                daemon.crash().await;
                daemon = Daemon::boot(&h, &truth.services()).await;
                truth.before = None;
            }
        } else {
            truth.edit(next, "stopped");
            restart = true;
        }
        settle().await;
        if restart {
            truth.log += "restart\n";
            daemon.shut_down().await;
            daemon = Daemon::boot(&h, &truth.services()).await;
            truth.before = None;
        }
        daemon.request_all().await;
        settle().await;

        let children = h.process_spawner.children();
        for entry in &truth.config {
            let Some(spawned_before) = truth.disabled.get(entry.command) else {
                continue;
            };
            let started = children[*spawned_before..]
                .iter()
                .any(|c| c.binary == entry.command);
            assert!(
                daemon.is_disabled(entry.name) && !started,
                "{}{} is {} and disabled, but came up",
                truth.log,
                entry.name,
                entry.command
            );
        }
    }
    daemon.shut_down().await;
    h.cleanup().await;
}

/// Disable, enable, and stop services. Those that are disabled without reason
/// are mostly enabled, or soon nothing would be left to go wrong.
async fn operate_at_random(h: &TestHarness, daemon: &Daemon, truth: &mut Truth, r: &mut Random) {
    for entry in truth.config.clone() {
        let handle = daemon.state.registry.get(entry.name).unwrap();
        let wrongly = !truth.disabled.contains_key(entry.command);
        if !daemon.is_disabled(entry.name) {
            if r.percent(35) {
                handle.disable().await;
                let spawned = h.process_spawner.children().len();
                truth.disabled.insert(entry.command, spawned);
                truth.log += &format!("disable {}\n", entry.name);
            } else if r.percent(30) {
                handle.begin_drain(DrainReason::UserKilled).await;
            }
        } else if r.percent(if wrongly { 80 } else { 10 }) {
            handle.enable().await;
            truth.enable(&entry);
            truth.log += &format!("enable {}\n", entry.name);
        }
    }
    settle().await;
}

/// Enabling a renamed service lasts, although `migrate_from` is still there.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn enabling_a_renamed_service_outlasts_a_restart() {
    for stopped in [false, true] {
        let h = build_harness(vec![]).await;
        let mut daemon = Daemon::boot(&h, &[("old", None, "A")]).await;
        daemon.state.registry.get("old").unwrap().disable().await;
        let renamed: &[Service] = &[("new", Some("old"), "A")];
        if stopped {
            daemon.shut_down().await;
            daemon = Daemon::boot(&h, renamed).await;
        } else {
            daemon.reload(renamed).await;
        }
        assert!(daemon.is_disabled("new"));
        daemon.state.registry.get("new").unwrap().enable().await;
        for _ in 0..2 {
            daemon.shut_down().await;
            daemon = Daemon::boot(&h, renamed).await;
            assert!(!daemon.is_disabled("new"), "stopped: {stopped}");
        }
        daemon.shut_down().await;
        h.cleanup().await;
    }
}
