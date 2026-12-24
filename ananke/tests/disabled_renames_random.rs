//! Integration test: random edits of a config, with restarts and crashes, never
//! bring a service that the operator disabled up enabled, nor give a service
//! the logs and metrics of another.
#![cfg(feature = "test-fakes")]

mod common;

use std::{collections::BTreeMap, path::Path, time::Duration};

use ananke::config::load_config_from_str;
use ananke_db::Database;
use ananke_placement::DrainReason;
use common::{
    TestHarness, build_harness,
    daemon::{Daemon, PATH, Service, settle, toml},
};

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
    /// The service id of each name, under which its logs and metrics are.
    histories: BTreeMap<&'static str, i64>,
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

    /// What a boot does with the histories: each `migrate_from` takes the one of
    /// the old name along, unless the new name has its own. They apply in order
    /// of name, but one that takes a name's history away goes before one that
    /// brings that name another.
    fn rename_histories(&mut self) {
        let mut renames: BTreeMap<_, _> = self
            .config
            .iter()
            .filter_map(|e| Some((e.name, e.migrate_from?)))
            .collect();
        while let Some((&new, &old)) = renames
            .iter()
            .find(|(new, _)| renames.values().all(|old| old != *new))
        {
            renames.remove(new);
            if !self.histories.contains_key(new)
                && let Some(id) = self.histories.remove(old)
            {
                self.histories.insert(new, id);
            }
        }
        assert!(renames.is_empty(), "a valid config has no cycles");
    }

    /// Compare the histories with those in the database. A name without one may
    /// have been given a new one, but not another name's.
    async fn check_histories(&mut self, db: &Database) {
        let known: Vec<_> = self.histories.values().copied().collect();
        for name in NAMES {
            let id = db.resolve_service_id(name).await.unwrap();
            let Some(want) = self.histories.get(name) else {
                if let Some(id) = id {
                    assert!(
                        !known.contains(&id),
                        "{}{name} has the history of another service",
                        self.log
                    );
                    self.histories.insert(name, id);
                }
                continue;
            };
            assert_eq!(id, Some(*want), "{}history of {name}", self.log);
        }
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

/// Start the daemon with the config as it is, and check where the histories went.
/// Whatever ran before may have added some, but cannot have moved any.
async fn boot(h: &TestHarness, truth: &mut Truth) -> Daemon {
    truth.check_histories(&h.state.db).await;
    truth.rename_histories();
    let daemon = Daemon::boot(h, &truth.services()).await;
    truth.check_histories(&h.state.db).await;
    truth.before = None;
    daemon
}

/// Edit a config at random, with a running daemon or a stopped one, disable and
/// enable services in between, and stop the daemon at bad moments. No service
/// that is really disabled may come up, and every history has to stay with the
/// service that `migrate_from` gives it to.
#[test]
fn random_edits_keep_disables_and_histories_with_their_services() {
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
        histories: BTreeMap::new(),
        log: format!("seed {seed}\n"),
    };
    truth.edit(truth.declared_edit(&mut r), "boot");
    let h = build_harness(vec![]).await;
    let mut daemon = boot(&h, &mut truth).await;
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
                daemon = boot(&h, &mut truth).await;
            }
        } else {
            truth.edit(next, "stopped");
            restart = true;
        }
        settle().await;
        if restart {
            truth.log += "restart\n";
            daemon.shut_down().await;
            daemon = boot(&h, &mut truth).await;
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
