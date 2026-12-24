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
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};

use ananke::{
    api::{management, openai},
    supervise::{drain::DrainReason, state::ServiceState},
};
use ananke_api::events::Event;
use ananke_system::{FakeProcessState, FakeSpawner, InMemoryFs, container::FakeContainerEngine};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::Request,
    routing::any,
};
use common::{
    TestHarness, build_harness,
    daemon::{Daemon, settle},
    synth_gguf,
};
use serde_json::Value;
use tower::util::ServiceExt;

/// How many private ports each test has.
const PORTS: u16 = 8;

/// The daemon under test, with a server on every private port that answers for
/// the child that was launched there.
struct Fixture {
    h: TestHarness,
    daemon: Daemon,
    containers: Arc<FakeContainerEngine>,
    first_port: u16,
    /// Each service's own port, which it keeps by name.
    public: BTreeMap<&'static str, u16>,
}

/// A service of the config: its name, and what it runs.
type Service = (&'static str, Kind);

#[derive(Clone, Copy)]
enum Kind {
    LlamaCpp,
    Command,
    /// A command with a `private_port`, counted from the first of the range.
    Fixed(u16),
    /// A command in a container that listens on port 9000 of its own network.
    Bridged,
    /// A command in a container on the host's network.
    HostNetwork,
    /// A llama-cpp service with a `migrate_from`.
    RenamedFrom(&'static str),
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
        serve_children(listeners, &h.process_spawner);
        let model = synth_gguf::Builder::new().arch("qwen3").build();
        let fs = InMemoryFs::new().with("/m.gguf", model);
        let config = toml(services, first_port, &public);
        let daemon = Daemon::boot_from(&h, fs, &config).await;
        Self {
            h,
            daemon,
            containers,
            first_port,
            public,
        }
    }

    async fn reload(&self, services: &[Service]) {
        let config = toml(services, self.first_port, &self.public);
        self.daemon.reload_from(config).await;
    }

    /// Ask for `name` every way there is, and check that its own child answers
    /// each time.
    async fn assert_reaches_its_child(&self, name: &str) {
        let chat = self.openai("/v1/chat/completions", name).await;
        assert_eq!(chat, name, "through the OpenAI route");
        let direct = reqwest::get(format!("http://127.0.0.1:{}/", self.public[name]))
            .await
            .unwrap();
        let direct = direct.text().await.unwrap();
        assert_eq!(direct, name, "through the per-service port");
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
            Kind::Bridged => container("network = \"bridge\", container_port = 9000"),
            Kind::HostNetwork => container("network = \"host\""),
            Kind::RenamedFrom(old) => format!("{llama_cpp}\nmigrate_from = \"{old}\""),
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
fn serve_children(listeners: Vec<TcpListener>, spawner: &Arc<FakeSpawner>) {
    for listener in listeners {
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let spawner = spawner.clone();
        let app = Router::new().fallback(any(move || async move {
            match children_on(&spawner, port).as_slice() {
                [name] => (axum::http::StatusCode::OK, name.clone()),
                [] => (
                    axum::http::StatusCode::BAD_GATEWAY,
                    format!("no child on port {port}"),
                ),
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

/// A removed service holds its port until its child is gone. The rename is the
/// same service to the operator, but its children overlap no less.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_addition_stays_off_the_port_of_a_service_that_is_stopping() {
    let f = Fixture::boot(&llama_cpp(&["beta", "gamma"])).await;
    f.h.process_spawner.set_ignore_sigterm(true);
    f.assert_reaches_its_child("beta").await;
    f.h.process_spawner.set_ignore_sigterm(false);

    let services = [
        ("alpha", Kind::RenamedFrom("beta")),
        ("delta", Kind::LlamaCpp),
        ("gamma", Kind::LlamaCpp),
    ];
    let config = toml(&services, f.first_port, &f.public);
    let (_, hash) = f.daemon.state.config.raw();
    f.daemon.state.config.apply(config, hash).await.unwrap();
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

/// `gamma` runs on the second port, so a config that fixes that port for
/// another service has to be turned away whole.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_rejected_reload_leaves_everything_running() {
    let f = Fixture::boot(&[("beta", Kind::Command), ("gamma", Kind::Command)]).await;
    f.assert_reaches_its_child("beta").await;
    f.assert_reaches_its_child("gamma").await;
    let mut events = f.daemon.state.events.subscribe();

    let services = [
        ("alpha", Kind::Command),
        ("beta", Kind::Fixed(1)),
        ("gamma", Kind::Command),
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
