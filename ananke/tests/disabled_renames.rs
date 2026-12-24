//! Integration test: no sequence of declared renames brings a service that the
//! operator disabled up enabled, whether the config changes under a running
//! daemon or while it is stopped, nor does a restart afterwards.
#![cfg(feature = "test-fakes")]

mod common;

use std::{collections::BTreeSet, path::PathBuf, sync::Arc, time::Duration};

use ananke::{
    config::manager::ConfigManager,
    daemon::{app_state::AppState, apply_renames},
    supervise::{
        provision::provision_service,
        reconciler,
        registry::SupervisorRegistry,
        state::{DisableReason, ServiceState},
    },
};
use ananke_events::EventBus;
use ananke_system::{Fs, InMemoryFs};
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
        title: "swap",
        undeclared: false,
        overreach: &[("A", "a")],
        configs: &[
            &[("a", None, "A"), ("b", None, "B")],
            &[("tmp", Some("a"), "A"), ("a", Some("b"), "B")],
            &[("b", Some("tmp"), "A"), ("a", None, "B")],
        ],
    },
    Scenario {
        title: "swap, keeping migrate_from",
        undeclared: false,
        overreach: &[("A", "a")],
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
