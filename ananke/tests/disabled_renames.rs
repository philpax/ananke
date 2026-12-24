//! Integration test: no sequence of declared renames brings a service that the
//! operator disabled up enabled, whether the config changes under a running
//! daemon or while it is stopped, nor does a restart afterwards.
#![cfg(feature = "test-fakes")]

mod common;

use std::{collections::BTreeSet, path::Path, time::Duration};

use ananke_db::Database;
use ananke_system::FakeProcessState;
use common::{
    TestHarness, build_harness,
    daemon::{Daemon, Service, settle, toml},
};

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

/// The second rename starts from a name that has a disable but no row yet, and
/// ends at one that has a row from before.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_second_rename_during_a_drain_keeps_the_disable() {
    let h = build_harness(vec![]).await;
    h.process_spawner.set_ignore_sigterm(true);
    let before = [
        ("old", None, "A"),
        ("new", None, "B"),
        ("slow", None, "SLOW"),
    ];
    let daemon = Daemon::boot(&h, &before).await;
    daemon.state.registry.get("old").unwrap().disable().await;
    let spawned_before = h.process_spawner.children().len();

    let first = [("mid", Some("old"), "A"), ("old", None, "C")];
    reload_with_a_slow_drain(&h, &daemon, &first).await;
    let second = [("new", Some("mid"), "A"), ("old", None, "C")];
    daemon.reload(&second).await;
    assert!(daemon.is_disabled("new"));
    daemon.shut_down().await;

    let daemon = Daemon::boot(&h, &second).await;
    assert!(daemon.is_disabled("new"));
    let children = h.process_spawner.children();
    assert!(children[spawned_before..].iter().all(|c| c.binary != "A"));
    daemon.shut_down().await;
    h.cleanup().await;
}

/// A rename whose disable could not be stored is tried again on the next reload.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rename_that_failed_to_carry_its_disable_is_not_forgotten() {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("failed_carry.sqlite");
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
