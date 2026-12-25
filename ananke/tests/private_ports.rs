//! Integration tests: every request reaches the right service's child across
//! config reloads.
//!
//! ananke assigns private ports in config order. It used to assign them afresh
//! on every reload, so a service that sorted before others shifted their ports:
//! the OpenAI listener then forwarded to a port with nothing on it, or with
//! another service's child, and the next start launched the child on a port
//! that its supervisor did not probe.
#![cfg(feature = "test-fakes")]

mod common;

use std::{
    collections::BTreeMap,
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
    time::Duration,
};

use ananke::{
    api::{management, openai},
    supervise::{EnsureSource, drain::DrainReason, state::ServiceState},
};
use ananke_api::{events::Event, shared::FailureKind};
use ananke_db::models::ServiceFailure;
use ananke_system::{FakeProcessState, FakeSpawner, InMemoryFs, container::FakeContainerEngine};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    routing::any,
};
use common::{
    TestHarness, build_harness,
    daemon::{Daemon, settle},
    random::Random,
    synth_gguf,
};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};
use tower::util::ServiceExt;

/// How many private ports each test has.
const PORTS: u16 = 8;

/// The health timeout of [`Kind::SlowToLoad`].
const HEALTH_TIMEOUT: Duration = Duration::from_secs(5);

/// The daemon under test, with a server on every private port that answers for
/// the child that was launched there.
struct Fixture {
    h: TestHarness,
    daemon: Daemon,
    containers: Arc<FakeContainerEngine>,
    /// Whether the health check of [`Kind::SlowToLoad`] passes.
    loaded: Arc<AtomicBool>,
    /// Without a pool, as a kept connection would outlive a proxy that closes.
    client: reqwest::Client,
    first_port: u16,
    /// Each service's own port, which it keeps by name.
    public: BTreeMap<&'static str, u16>,
}

/// A service of the config: its name, and what it runs.
type Service = (&'static str, Kind);

#[derive(Debug, Clone, Copy)]
enum Kind {
    LlamaCpp,
    Command,
    /// A command with a `private_port`, counted from the first of the range.
    Fixed(u16),
    /// The same, with a health check that passes once [`Fixture::loaded`] is set.
    SlowToLoad(u16),
    /// A command in a container that listens on port 9000 of its own network.
    Bridged,
    /// A command in a container on the host's network.
    HostNetwork,
    /// A llama-cpp service with a `migrate_from`.
    RenamedFrom(&'static str),
    /// A llama-cpp service with an alias.
    Aliased(&'static str),
}

impl Fixture {
    async fn boot(services: &[Service]) -> Self {
        let mut h = build_harness(vec![]).await;
        let containers = Arc::new(FakeContainerEngine::new());
        h.state.system.container_engine = containers.clone();
        let names = ["alpha", "beta", "gamma", "delta"];
        let mut listeners = free_ports(names.len() as u16);
        let port = |listener: &TcpListener| listener.local_addr().unwrap().port();
        let first_port = port(&listeners[0]);
        let released = listeners.split_off(usize::from(PORTS));
        let public = names.into_iter().zip(released.iter().map(port)).collect();
        // The proxies bind these themselves.
        drop(released);
        let loaded = Arc::default();
        serve_children(listeners, &h.process_spawner, &loaded);
        let model = synth_gguf::Builder::new().arch("qwen3").build();
        let fs = InMemoryFs::new().with("/m.gguf", model);
        let config = toml(services, first_port, &public);
        let daemon = Daemon::boot_from(&h, fs, &config).await;
        Self {
            h,
            daemon,
            containers,
            loaded,
            client: reqwest::Client::builder()
                .pool_max_idle_per_host(0)
                .build()
                .unwrap(),
            first_port,
            public,
        }
    }

    async fn reload(&self, services: &[Service]) {
        self.apply(services).await;
        settle().await;
    }

    /// Edit the config, without waiting for what follows from it.
    async fn apply(&self, services: &[Service]) {
        let (_, hash) = self.daemon.state.config.raw();
        let config = toml(services, self.first_port, &self.public);
        self.daemon.state.config.apply(config, hash).await.unwrap();
    }

    /// Ask for `name` every way there is, and check that its own child answers
    /// each time.
    async fn assert_reaches_its_child(&self, name: &str) {
        let chat = self.openai("/v1/chat/completions", name).await;
        assert_eq!(chat, name, "through the OpenAI route");
        assert_eq!(self.direct(name).await, name, "through its own port");
    }

    /// Check that the child of `name` answers what is asked of `alias`.
    async fn assert_alias_reaches(&self, alias: &str, name: &str) {
        let chat = self.openai("/v1/chat/completions", alias).await;
        assert_eq!(chat, name, "through the OpenAI route");
        assert_eq!(self.openai("/props", alias).await, name, "natively");
    }

    /// Check that `answer` refuses a start because `holder` is on `port`, which
    /// counts from the first of the range.
    fn assert_in_use(&self, answer: &str, port: u16, holder: &str) {
        let port = self.first_port + port;
        let reason = format!("private port {port} is in use by service {holder}");
        assert!(answer.contains(&reason), "{answer}");
    }

    /// Check what `gamma`'s failures are, newest first: a crash, or a start that
    /// the named service kept off its port.
    async fn assert_history(&self, expected: &[&str]) {
        let db = &self.daemon.state.db;
        let id = db.resolve_service_id("gamma").await.unwrap().unwrap();
        let failures = db.recent_service_failures(id, 50).await.unwrap();
        let is = |failure: &ServiceFailure, expected: &str| match expected {
            "crash" => failure.kind == FailureKind::Crashed,
            holder => {
                self.assert_in_use(&failure.message, 3, holder);
                failure.kind == FailureKind::LaunchFailed && failure.consequence.is_none()
            }
        };
        assert_eq!(failures.len(), expected.len(), "{failures:?}");
        let mut pairs = failures.iter().zip(expected);
        assert!(pairs.all(|(f, e)| is(f, e)), "{failures:?}");
    }

    /// The answer on the service's own port, or the error without one.
    async fn direct(&self, name: &str) -> String {
        let url = format!("http://127.0.0.1:{}/", self.public[name]);
        match self.client.get(url).send().await {
            Ok(answer) => answer.text().await.unwrap_or_else(|e| e.to_string()),
            Err(e) => e.to_string(),
        }
    }

    /// Check that each live child has its port to itself, and is known by it.
    fn assert_one_child_per_port(&self, log: &str) {
        let children = self.children();
        for (port, name) in &children {
            let on_it = children.iter().filter(|(other, _)| other == port);
            assert_eq!(on_it.count(), 1, "{log}{children:?}");
            let known = self.daemon.state.config.child_port(name);
            assert_eq!(known, Some(self.first_port + port), "{log}{name}");
        }
    }

    async fn openai(&self, path: &str, model: &str) -> String {
        let request = Request::post(path)
            .header("content-type", "application/json")
            .body(Body::from(format!(r#"{{"model":"{model}"}}"#)))
            .unwrap();
        body(openai::router(self.daemon.state.clone()), request).await
    }

    /// What the management API reports as the private port, counted from the
    /// first of the range.
    async fn reported_port(&self, name: &str) -> u64 {
        let detail = self.management(&format!("/api/services/{name}")).await;
        let detail: Value = serde_json::from_str(&detail).unwrap();
        detail["private_port"].as_u64().unwrap() - u64::from(self.first_port)
    }

    async fn management(&self, path: &str) -> String {
        let app = management::register(Router::new(), self.daemon.state.clone());
        body(app, Request::get(path).body(Body::empty()).unwrap()).await
    }

    async fn stop(&self, name: &str) {
        let handle = self.daemon.state.registry.get(name).unwrap();
        handle.begin_drain(DrainReason::UserKilled).await;
        settle().await;
        assert_eq!(handle.peek_state(), ServiceState::Idle, "{name}");
    }

    /// The services with a live child, by their port counted from the first of
    /// the range.
    fn children(&self) -> Vec<(u16, String)> {
        let on = |i| children_on(&self.h.process_spawner, self.first_port + i);
        (0..PORTS)
            .flat_map(|i| on(i).into_iter().map(move |name| (i, name)))
            .collect()
    }

    async fn shut_down(self) {
        self.daemon.shut_down().await;
        self.h.cleanup().await;
    }
}

async fn body(app: Router, request: Request<Body>) -> String {
    let response = app.oneshot(request).await.unwrap();
    let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn toml(services: &[Service], first_port: u16, public: &BTreeMap<&str, u16>) -> String {
    let mut config = format!(
        "[daemon]\nprivate_port_start = {first_port}\nprivate_port_end = {}\n",
        first_port + PORTS - 1
    );
    for (name, kind) in services {
        let llama_cpp = format!(
            "template = \"llama-cpp\"\nmodel = \"/m.gguf\"\n\
             extra_args = [\"--name\", \"{name}\"]\n\
             devices.placement_override = {{ cpu = 100 }}"
        );
        let command = format!(
            "template = \"command\"\nallocation = {{ mode = \"static\", reserve_gb = 1 }}\n\
             command = [\"child\", \"--name\", \"{name}\", \"--port\", \"${{port}}\"]\n\
             shutdown_command = [\"stop\", \"${{port}}\"]\n\
             openai_proxy = {{ upstream_model = \"{name}\" }}"
        );
        let container = |network| {
            format!(
                "template = \"command\"\nallocation = {{ mode = \"static\", reserve_gb = 1 }}\n\
                 command = [\"serve\", \"${{listen_host}}:${{listen_port}}\"]\n\
                 health.http = \"\"\ncontainer = {{ image = \"serve\", {network} }}"
            )
        };
        let kind = match kind {
            Kind::LlamaCpp => llama_cpp,
            Kind::Command => command,
            Kind::Fixed(port) => format!("{command}\nprivate_port = {}", first_port + port),
            Kind::SlowToLoad(port) => format!(
                "{command}\nprivate_port = {}\n\
                 health = {{ http = \"/loaded\", timeout = \"{}s\" }}",
                first_port + port,
                HEALTH_TIMEOUT.as_secs()
            ),
            Kind::Bridged => container("network = \"bridge\", container_port = 9000"),
            Kind::HostNetwork => container("network = \"host\""),
            Kind::RenamedFrom(old) => format!("{llama_cpp}\nmigrate_from = \"{old}\""),
            Kind::Aliased(alias) => {
                format!("{llama_cpp}\n[[service.alias]]\nname = \"{alias}\"")
            }
        };
        config += &format!(
            "[[service]]\nname = \"{name}\"\nport = {}\nlifecycle = \"on_demand\"\n\
             devices.placement = \"cpu-only\"\n{kind}\n",
            public[name]
        );
    }
    config
}

/// Listen on [`PORTS`] and `more` consecutive free ports. They are below the range that the system hands out from, and
/// each process and test starts elsewhere, so nobody else takes one that is
/// released to be bound again later on.
fn free_ports(more: u16) -> Vec<TcpListener> {
    static BLOCK: AtomicU32 = AtomicU32::new(0);
    std::iter::repeat_with(|| std::process::id() * 8 + BLOCK.fetch_add(1, Ordering::Relaxed))
        .map(|block| 20_000 + (block * 16 % 12_000) as u16)
        .find_map(|first| {
            let ports = first..first + PORTS + more;
            let listeners = ports.map(|port| TcpListener::bind(("127.0.0.1", port)));
            listeners.collect::<Result<_, _>>().ok()
        })
        .unwrap()
}

/// Answer on every one of `listeners` for the child that was launched on its
/// port.
fn serve_children(
    listeners: Vec<TcpListener>,
    spawner: &Arc<FakeSpawner>,
    loaded: &Arc<AtomicBool>,
) {
    for listener in listeners {
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let spawner = spawner.clone();
        let (loaded, children) = (loaded.clone(), spawner.clone());
        let is_loaded = any(move || async move {
            if loaded.load(Ordering::Relaxed) && !children_on(&children, port).is_empty() {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            }
        });
        let app = Router::new()
            .route("/loaded", is_loaded)
            .fallback(any(move || async move {
                match children_on(&spawner, port).as_slice() {
                    [name] => (StatusCode::OK, name.clone()),
                    [] => (StatusCode::BAD_GATEWAY, format!("no child on port {port}")),
                    many => panic!("port {port} is shared by {many:?}"),
                }
            }));
        tokio::spawn(async move { axum::serve(listener, app).await });
    }
}

/// The services whose live children were launched on `port`.
fn children_on(spawner: &FakeSpawner, port: u16) -> Vec<String> {
    let arg = |args: &[String], flag: &str| {
        let at = args.iter().position(|a| a == flag)?;
        args.get(at + 1).cloned()
    };
    spawner
        .children()
        .iter()
        .filter(|c| c.state == FakeProcessState::Running)
        .filter(|c| arg(&c.args, "--port") == Some(port.to_string()))
        .filter_map(|c| arg(&c.args, "--name"))
        .collect()
}

fn llama_cpp(names: &[&'static str]) -> Vec<Service> {
    names.iter().map(|name| (*name, Kind::LlamaCpp)).collect()
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_reload_leaves_the_other_services_ports_alone() {
    let f = Fixture::boot(&llama_cpp(&["beta", "gamma"])).await;
    f.assert_reaches_its_child("beta").await;
    f.assert_reaches_its_child("gamma").await;

    f.reload(&llama_cpp(&["alpha", "beta", "gamma"])).await;
    for name in ["beta", "gamma", "alpha"] {
        f.assert_reaches_its_child(name).await;
        assert_eq!(f.openai("/props", name).await, name, "natively");
    }

    f.stop("beta").await;
    f.assert_reaches_its_child("beta").await;

    f.reload(&llama_cpp(&["gamma"])).await;
    f.assert_reaches_its_child("gamma").await;
    f.shut_down().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_alias_follows_the_port_of_its_service() {
    let services = [("beta", Kind::Aliased("agent")), ("gamma", Kind::LlamaCpp)];
    let f = Fixture::boot(&services).await;
    f.assert_reaches_its_child("gamma").await;
    f.assert_alias_reaches("agent", "beta").await;

    f.reload(&[&[("alpha", Kind::LlamaCpp)][..], &services].concat())
        .await;
    f.assert_reaches_its_child("alpha").await;
    f.assert_alias_reaches("agent", "beta").await;
    f.stop("beta").await;
    f.assert_alias_reaches("agent", "beta").await;
    f.shut_down().await;
}

/// One edit removes `beta` and makes its name an alias of `gamma`. The old
/// child is still on its port, and still known by the name that is asked for.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_alias_does_not_lead_to_the_removed_service_of_that_name() {
    let f = Fixture::boot(&llama_cpp(&["beta", "gamma"])).await;
    f.h.process_spawner.set_ignore_sigterm(true);
    f.assert_reaches_its_child("beta").await;

    f.apply(&[("gamma", Kind::Aliased("beta"))]).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(f.children(), [(0, "beta".into())], "beta is still stopping");
    f.assert_alias_reaches("beta", "gamma").await;
    f.shut_down().await;
}

/// A removed service holds its port until its child is gone. The rename is the
/// same service to the operator, but its children overlap no less.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_addition_stays_off_the_port_of_a_service_that_is_stopping() {
    let f = Fixture::boot(&llama_cpp(&["beta", "gamma"])).await;
    f.h.process_spawner.set_ignore_sigterm(true);
    f.assert_reaches_its_child("beta").await;
    f.h.process_spawner.set_ignore_sigterm(false);

    f.apply(&[
        ("alpha", Kind::RenamedFrom("beta")),
        ("delta", Kind::LlamaCpp),
        ("gamma", Kind::LlamaCpp),
    ])
    .await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(f.children(), [(0, "beta".into())], "beta is still stopping");
    assert_eq!(f.reported_port("alpha").await, 2);
    assert_eq!(f.reported_port("delta").await, 3);
    f.assert_reaches_its_child("gamma").await;

    settle().await;
    for name in ["alpha", "delta", "gamma"] {
        f.assert_reaches_its_child(name).await;
    }
    f.shut_down().await;
}

/// The child stays where it is until the service next starts, and so do its
/// requests, its shutdown command, and what the API reports.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_running_service_takes_a_new_fixed_port_at_its_next_start() {
    let f = Fixture::boot(&[("beta", Kind::Command), ("gamma", Kind::Command)]).await;
    f.assert_reaches_its_child("beta").await;

    let beta = ("beta", Kind::Fixed(5));
    f.reload(&[beta, ("gamma", Kind::Command)]).await;
    f.assert_reaches_its_child("beta").await;
    assert_eq!(f.reported_port("beta").await, 0);

    // The port is not in the config any more, but it is still in use.
    f.reload(&[("alpha", Kind::Command), beta, ("gamma", Kind::Command)])
        .await;
    f.assert_reaches_its_child("alpha").await;
    f.assert_reaches_its_child("beta").await;
    assert_eq!(f.children(), [(0, "beta".into()), (2, "alpha".into())]);

    f.stop("beta").await;
    let spawned = f.h.process_spawner.children();
    let stop = spawned.iter().find(|c| c.binary == "stop").unwrap();
    assert_eq!(stop.args, [f.first_port.to_string()]);
    assert_eq!(f.reported_port("beta").await, 5);
    f.assert_reaches_its_child("beta").await;
    assert_eq!(f.children(), [(2, "alpha".into()), (5, "beta".into())]);
    f.shut_down().await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rejected_reload_leaves_everything_running() {
    let f = Fixture::boot(&[("beta", Kind::Command), ("gamma", Kind::Command)]).await;
    f.assert_reaches_its_child("beta").await;
    f.assert_reaches_its_child("gamma").await;
    let mut events = f.daemon.state.events.subscribe();

    // The same name twice is an error.
    let services = [
        ("alpha", Kind::Command),
        ("beta", Kind::Fixed(1)),
        ("beta", Kind::Command),
    ];
    let config = toml(&services, f.first_port, &f.public);
    let (before, hash) = f.daemon.state.config.raw();
    let rejected = f.daemon.state.config.apply(config, hash).await;
    assert!(rejected.is_err());
    settle().await;

    assert_eq!(f.daemon.state.config.raw().0, before);
    assert!(f.daemon.state.registry.get("alpha").is_none());
    while let Ok(event) = events.try_recv() {
        assert!(!matches!(event, Event::ConfigReloaded { .. }));
    }
    f.assert_reaches_its_child("beta").await;
    f.assert_reaches_its_child("gamma").await;
    assert_eq!(f.children(), [(0, "beta".into()), (1, "gamma".into())]);
    f.shut_down().await;
}

/// Whichever network a container is on, what it is told to listen on or
/// published to is the port that requests go to.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_container_follows_the_same_port() {
    let services = [("beta", Kind::Bridged), ("gamma", Kind::HostNetwork)];
    let f = Fixture::boot(&services).await;
    f.reload(&[&[("alpha", Kind::Command)][..], &services].concat())
        .await;
    // Containers that keep running.
    (0..4).for_each(|_| f.containers.wait_block());
    f.daemon.request_all().await;
    settle().await;

    assert_eq!(f.reported_port("beta").await, 0);
    let create = f.management("/api/services/beta/command").await;
    let published = format!("127.0.0.1:{}:9000", f.first_port);
    assert!(create.contains(&published), "{create}");

    assert_eq!(f.reported_port("gamma").await, 1);
    let mut commands: Vec<_> = f
        .containers
        .snapshot()
        .into_iter()
        .map(|c| c.command.join(" "))
        .collect();
    commands.sort();
    let gamma = format!("serve 127.0.0.1:{}", f.first_port + 1);
    assert_eq!(commands, ["serve 0.0.0.0:9000", &gamma]);
    f.shut_down().await;
}

/// One edit removes `beta` and gives its port to `gamma`, which can start before
/// `beta` has stopped.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_is_refused_until_a_stopping_service_has_left_its_port() {
    let f = Fixture::boot(&[("beta", Kind::Command), ("gamma", Kind::Command)]).await;
    f.h.process_spawner.set_ignore_sigterm(true);
    f.assert_reaches_its_child("beta").await;

    f.apply(&[("gamma", Kind::Fixed(0))]).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let refused = f.openai("/v1/chat/completions", "gamma").await;
    assert_eq!(f.children(), [(0, "beta".into())], "{refused}");
    f.assert_in_use(&refused, 0, "beta");

    // The stop grace, and the shutdown command, which never ends.
    tokio::time::sleep(Duration::from_secs(60)).await;
    f.assert_reaches_its_child("gamma").await;
    f.shut_down().await;
}

/// Edits pile up while `beta` stops. `gamma` is out of the config by then, but
/// the reconciler has yet to close its port, so a request can still start it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_removed_service_cannot_start_on_a_port_that_is_given_away() {
    let services = [
        ("beta", Kind::Command),
        ("delta", Kind::Command),
        ("gamma", Kind::Command),
    ];
    let f = Fixture::boot(&services).await;
    f.h.process_spawner.set_ignore_sigterm(true);
    f.assert_reaches_its_child("beta").await;

    f.apply(&services[1..]).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    f.apply(&services[1..2]).await;
    f.apply(&[("delta", Kind::Fixed(2))]).await;
    f.assert_reaches_its_child("delta").await;
    let refused = f.direct("gamma").await;
    assert_eq!(
        f.children(),
        [(0, "beta".into()), (2, "delta".into())],
        "{refused}"
    );
    f.assert_in_use(&refused, 2, "delta");
    f.shut_down().await;
}

/// The operator's choice comes first, whatever ananke had assigned before.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_fixed_port_wins_over_an_assigned_one() {
    let f = Fixture::boot(&[("beta", Kind::Command), ("gamma", Kind::Command)]).await;
    f.assert_reaches_its_child("beta").await;

    f.reload(&[("beta", Kind::Command), ("gamma", Kind::Fixed(0))])
        .await;
    let refused = f.direct("gamma").await;
    f.assert_in_use(&refused, 0, "beta");
    f.assert_reaches_its_child("beta").await;

    f.stop("beta").await;
    f.assert_reaches_its_child("beta").await;
    f.assert_reaches_its_child("gamma").await;
    assert_eq!(f.children(), [(0, "gamma".into()), (2, "beta".into())]);
    f.shut_down().await;
}

/// Such as two variants of one external server, of which only one can be up.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn services_with_the_same_fixed_port_run_in_turn() {
    let f = Fixture::boot(&[("beta", Kind::Fixed(3)), ("gamma", Kind::Fixed(3))]).await;
    f.assert_reaches_its_child("beta").await;
    let refused = f.openai("/v1/chat/completions", "gamma").await;
    f.assert_in_use(&refused, 3, "beta");
    f.assert_reaches_its_child("beta").await;

    // The port is free as soon as the stop is acknowledged, which is what a
    // start that evicts the other one goes by.
    settle().await;
    let beta = f.daemon.state.registry.get("beta").unwrap();
    beta.begin_drain(DrainReason::Eviction).await;
    f.assert_reaches_its_child("gamma").await;
    f.shut_down().await;
}

/// A start is probed where its child was launched for as long as it goes on,
/// which includes the time that it still has after its deadline.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_past_its_deadline_is_still_probed_on_its_own_port() {
    let f = Fixture::boot(&[("beta", Kind::SlowToLoad(3))]).await;
    let beta = f.daemon.state.registry.get("beta").unwrap();
    drop(beta.ensure(EnsureSource::UserRequest).await);
    tokio::time::sleep(HEALTH_TIMEOUT + Duration::from_secs(1)).await;
    f.apply(&[("beta", Kind::SlowToLoad(5))]).await;
    assert_eq!(beta.peek_state(), ServiceState::Starting);

    f.loaded.store(true, Ordering::Relaxed);
    f.assert_reaches_its_child("beta").await;
    assert_eq!(f.children(), [(3, "beta".into())]);
    assert_eq!(f.reported_port("beta").await, 3);
    f.shut_down().await;
}

/// `beta` has the port that `gamma` and `delta` want as well, and a client asks
/// for `gamma` every second. None of the refusals counts, and they are reported
/// once, so that they do not push `gamma`'s crash out of its history.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_start_that_is_refused_its_port_is_reported_once_and_never_counts() {
    let on = |name| (name, Kind::Fixed(3));
    let f = Fixture::boot(&[on("beta"), on("delta"), on("gamma")]).await;
    let refuse_for_two_minutes = async |holder| {
        f.assert_reaches_its_child(holder).await;
        for _ in 0..120 {
            f.assert_in_use(&f.direct("gamma").await, 3, holder);
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    };
    let gamma = f.daemon.state.registry.get("gamma").unwrap();
    f.assert_reaches_its_child("gamma").await;
    let mut events = f.daemon.state.events.subscribe();
    let pid = gamma.peek().pid.unwrap() as u32;
    assert!(f.h.process_spawner.exit(pid, 1));
    settle().await;

    refuse_for_two_minutes("beta").await;
    f.assert_history(&["beta", "crash"]).await;
    // Another service on the port is news.
    f.stop("beta").await;
    refuse_for_two_minutes("delta").await;
    f.assert_history(&["delta", "beta", "crash"]).await;
    // So is the same one, after `gamma` has run.
    f.stop("delta").await;
    f.assert_reaches_its_child("gamma").await;
    f.stop("gamma").await;
    refuse_for_two_minutes("delta").await;
    f.assert_history(&["delta", "delta", "beta", "crash"]).await;

    let mut told = 0;
    while let Ok(event) = events.try_recv() {
        told += usize::from(matches!(event, Event::StartFailed { .. }));
    }
    assert_eq!(told, 3, "one event for each on record");
    f.stop("delta").await;
    f.assert_reaches_its_child("gamma").await;
    f.shut_down().await;
}

const NAMES: [&str; 4] = ["alpha", "beta", "gamma", "delta"];

/// Random edits, starts, stops, and requests, at any moment of each other. No
/// two children are ever on one port, and no request reaches another service's
/// child. Afterwards, every service can still be reached.
#[test]
fn random_edits_never_mix_up_the_children() {
    for seed in 1..=50 {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .unwrap()
            .block_on(random_sequence(seed));
    }
}

async fn random_sequence(seed: u64) {
    let mut r = Random::new(seed);
    let mut log = format!("seed {seed}\n");
    // Without fixed ports in every other sequence.
    let kinds = if seed.is_multiple_of(2) { 2 } else { 5 };
    let mut services = random_services(&mut r, kinds);
    let f = Arc::new(Fixture::boot(&services).await);
    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..40 {
        let name = NAMES[r.below(NAMES.len())];
        f.h.process_spawner.set_ignore_sigterm(r.percent(50));
        log += &match r.below(10) {
            0..3 => {
                services = random_services(&mut r, kinds);
                f.apply(&services).await;
                format!("edit: {services:?}\n")
            }
            3..5 => {
                let handle = f.daemon.state.registry.get(name);
                tasks.spawn(async move {
                    if let Some(handle) = handle {
                        handle.begin_drain(DrainReason::UserKilled).await;
                    }
                });
                format!("stop {name}\n")
            }
            way => {
                let (f, log) = (f.clone(), log.clone());
                tasks.spawn(async move {
                    let answer = if way < 8 {
                        f.openai("/v1/chat/completions", name).await
                    } else {
                        f.direct(name).await
                    };
                    let another = NAMES.contains(&&*answer) && answer != name;
                    assert!(!another, "{log}{answer} answered for {name}");
                });
                format!("request {name}\n")
            }
        };
        tokio::time::sleep(Duration::from_millis([0, 1, 300, 4000][r.below(4)])).await;
        f.assert_one_child_per_port(&log);
    }

    log += "at rest\n";
    while let Some(task) = tasks.join_next().await {
        task.unwrap();
    }
    f.h.process_spawner.set_ignore_sigterm(false);
    // The reconciler may have several rounds of removals to go.
    tokio::time::sleep(Duration::from_secs(300)).await;
    for (name, _) in &services {
        // One at a time, as some have the same fixed port.
        for (other, _) in &services {
            let handle = f.daemon.state.registry.get(other).unwrap();
            handle.begin_drain(DrainReason::UserKilled).await;
        }
        settle().await;
        let answer = f.direct(name).await;
        assert_eq!(answer, *name, "{log}");
        assert_eq!(f.children().len(), 1, "{log}");
    }
    Arc::into_inner(f).unwrap().shut_down().await;
}

fn random_services(r: &mut Random, kinds: usize) -> Vec<Service> {
    let mut services = Vec::new();
    for name in NAMES {
        if r.percent(70) {
            let kind = match r.below(kinds) {
                0 => Kind::LlamaCpp,
                1 => Kind::Command,
                // Few ports, which are also the first that ananke assigns.
                _ => Kind::Fixed(r.below(4) as u16),
            };
            services.push((name, kind));
        }
    }
    services
}

/// `beta` crashes while a client is still sending, and `gamma` starts on the
/// port that they share.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_slow_upload_does_not_reach_another_service() {
    let f = Fixture::boot(&[("beta", Kind::Fixed(3)), ("gamma", Kind::Fixed(3))]).await;
    f.assert_reaches_its_child("beta").await;
    let mut upload = TcpStream::connect(("127.0.0.1", f.public["beta"]))
        .await
        .unwrap();
    let head = "POST / HTTP/1.1\r\nhost: beta\r\nconnection: close\r\ncontent-length: 10\r\n\r\n";
    upload.write_all(head.as_bytes()).await.unwrap();
    upload.write_all(b"first").await.unwrap();
    tokio::time::sleep(Duration::from_secs(1)).await;

    let children = f.h.process_spawner.children();
    f.h.process_spawner.exit(children.last().unwrap().pid, 1);
    tokio::time::sleep(Duration::from_secs(1)).await;
    f.assert_reaches_its_child("gamma").await;

    upload.write_all(b"-last").await.unwrap();
    let mut answer = String::new();
    upload.read_to_string(&mut answer).await.unwrap();
    assert!(answer.starts_with("HTTP/1.1 502"), "{answer}");
    f.shut_down().await;
}
