//! Integration test: a service removed by one reload and added back by a
//! later one serves on its per-service port again.
//!
//! The reconciler used to drain a removed service's supervisor but leave its
//! proxy listener running. Re-adding the service then failed to bind its port
//! ("Address already in use"), and the old listener answered every request
//! for the dead supervisor with "supervisor unreachable" until the daemon
//! restarted. Seen live on 2026-10-29, when a non-atomic write of the config
//! file made the watcher load an empty file and then the full one.
#![cfg(feature = "test-fakes")]

mod common;

use std::time::Duration;

use ananke::{
    config::ServiceConfig,
    supervise::{EnsureOutcome, await_ensure},
};
use ananke_system::FakeProcessState;
use common::{build_harness, minimal_llama_service, reload, wait_until};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

async fn health_status(client: &reqwest::Client, port: u16) -> Result<u16, reqwest::Error> {
    let resp = client
        .get(format!("http://127.0.0.1:{port}/health"))
        .send()
        .await?;
    Ok(resp.status().as_u16())
}

/// The status of the first answer on `port`. The listener binds inside the
/// proxy task, so give it a moment.
async fn first_answer(client: &reqwest::Client, port: u16) -> Option<u16> {
    for _ in 0..40 {
        if let Ok(status) = health_status(client, port).await {
            return Some(status);
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    None
}

#[tokio::test(flavor = "multi_thread")]
async fn removed_then_readded_service_serves_on_its_port() {
    let alpha = minimal_llama_service("alpha", 0);
    let h = build_harness(vec![alpha.clone()]).await;
    let alpha = h.state.config.effective().services[0].clone();

    let mut beta = minimal_llama_service("beta", common::free_port());
    beta.private_port = alpha.private_port;
    let port = beta.port;
    // A fresh connection per request, so a kept-alive connection to an old
    // listener cannot answer for a new one.
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();

    reload(&h, vec![alpha.clone(), beta.clone()], &["beta"]);
    wait_until("beta provisioned", || {
        h.state.registry.get("beta").is_some()
    })
    .await;
    assert_eq!(
        first_answer(&client, port).await,
        Some(200),
        "beta never answered on its port"
    );

    reload(&h, vec![alpha.clone()], &["beta"]);
    wait_until("beta removed", || h.state.registry.get("beta").is_none()).await;
    // The reconciler closes the listener right after unregistering beta.
    let mut refused = false;
    for _ in 0..40 {
        if health_status(&client, port).await.is_err() {
            refused = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        refused,
        "the removed service's port should refuse connections"
    );

    reload(&h, vec![alpha.clone(), beta.clone()], &["beta"]);
    wait_until("beta re-provisioned", || {
        h.state.registry.get("beta").is_some()
    })
    .await;
    assert_eq!(
        first_answer(&client, port).await,
        Some(200),
        "the re-added beta should serve on its port again"
    );

    // Its own supervisor answered, not the removed one's.
    let beta_handle = h.state.registry.get("beta").unwrap();
    assert_eq!(
        beta_handle.peek_state(),
        ananke::supervise::state::ServiceState::Running
    );

    h.cleanup().await;
}

/// A rename is a removal and an addition in one reload, and both want the
/// port. "alpha" sorts before "zeta", so taking the changes in name order
/// would bind the new listener while the old one is open. The single-threaded
/// runtime makes that order certain rather than a race.
#[tokio::test(flavor = "current_thread")]
async fn renamed_service_takes_over_the_port() {
    let h = build_harness(vec![minimal_llama_service("keep", 0)]).await;
    let keep = h.state.config.effective().services[0].clone();
    let mut zeta = minimal_llama_service("zeta", common::free_port());
    zeta.private_port = keep.private_port;
    let mut alpha = zeta.clone();
    alpha.name = "alpha".into();
    let port = zeta.port;
    let client = reqwest::Client::builder()
        .pool_max_idle_per_host(0)
        .build()
        .unwrap();

    reload(&h, vec![keep.clone(), zeta], &["zeta"]);
    assert_eq!(first_answer(&client, port).await, Some(200));

    reload(&h, vec![keep, alpha], &["alpha", "zeta"]);
    wait_until("the rename", || {
        h.state.registry.get("zeta").is_none() && h.state.registry.get("alpha").is_some()
    })
    .await;
    assert_eq!(
        first_answer(&client, port).await,
        Some(200),
        "the renamed service never bound the port"
    );
    let alpha = h.state.registry.get("alpha").unwrap();
    assert_eq!(
        alpha.peek_state(),
        ananke::supervise::state::ServiceState::Running,
        "the old service's supervisor answered"
    );

    h.cleanup().await;
}

/// A running service named `name` that ignores SIGTERM, so removing it takes
/// its whole 10 s `stop_grace`.
async fn add_slow_to_stop(h: &common::TestHarness, name: &str) -> ServiceConfig {
    let mut svc = minimal_llama_service(name, common::free_port());
    svc.private_port = h.echo_port;
    let mut services = h.state.config.effective().services.clone();
    services.push(svc.clone());
    reload(h, services, &[name]);
    wait_until("the service to be added", || {
        h.state.registry.get(name).is_some()
    })
    .await;
    h.process_spawner.set_ignore_sigterm(true);
    let handle = h.state.registry.get(name).unwrap();
    let started = await_ensure(&handle, Duration::from_secs(5)).await;
    assert!(matches!(started, EnsureOutcome::Ready { .. }));
    h.process_spawner.set_ignore_sigterm(false);
    svc
}

fn live_children(h: &common::TestHarness) -> usize {
    h.process_spawner
        .children()
        .iter()
        .filter(|c| c.state == FakeProcessState::Running)
        .count()
}

/// The config can change again while removed services drain. An addition takes
/// the config as it is by then: an edit to a service that is not up yet is in
/// no later change list, so nothing would correct it.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_addition_uses_the_config_as_it_is_after_the_drains() {
    let h = build_harness(vec![minimal_llama_service("keep", 0)]).await;
    let keep = h.state.config.effective().services[0].clone();
    add_slow_to_stop(&h, "slow").await;
    let mut added = minimal_llama_service("added", common::free_port());
    added.private_port = h.echo_port;

    reload(&h, vec![keep.clone(), added.clone()], &["added", "slow"]);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(live_children(&h), 1, "slow should still be draining");
    added.port = common::free_port();
    reload(&h, vec![keep, added.clone()], &[]);

    wait_until("the addition", || h.state.registry.get("added").is_some()).await;
    let client = reqwest::Client::new();
    assert_eq!(
        first_answer(&client, added.port).await,
        Some(200),
        "the added service is not on the port it was moved to"
    );

    h.cleanup().await;
}

/// Reading the config again for an addition means reading it again for the
/// removals too. Here the second edit gives the addition the port of a service
/// that the first had kept, and a proxy that fails to bind does not try again.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_addition_can_take_a_port_that_a_later_edit_frees() {
    let h = build_harness(vec![]).await;
    let mut leaving = minimal_llama_service("leaving", common::free_port());
    leaving.private_port = h.echo_port;
    reload(&h, vec![leaving.clone()], &["leaving"]);
    wait_until("leaving to be added", || {
        h.state.registry.get("leaving").is_some()
    })
    .await;
    add_slow_to_stop(&h, "slow").await;
    let mut added = minimal_llama_service("added", common::free_port());
    added.private_port = h.echo_port;

    reload(&h, vec![leaving.clone(), added.clone()], &["added", "slow"]);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(live_children(&h), 1, "slow should still be draining");
    added.port = leaving.port;
    reload(&h, vec![added.clone()], &["leaving"]);

    wait_until("the addition", || {
        h.state.registry.get("added").is_some() && h.state.registry.get("leaving").is_none()
    })
    .await;
    let client = reqwest::Client::new();
    assert_eq!(
        first_answer(&client, added.port).await,
        Some(200),
        "the added service never bound the port it was given"
    );

    h.cleanup().await;
}

/// One removal that is slow to drain holds up neither the others' ports nor
/// their drains.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removed_services_do_not_wait_for_each_other() {
    let h = build_harness(vec![minimal_llama_service("keep", 0)]).await;
    let keep = h.state.config.effective().services[0].clone();
    let one = add_slow_to_stop(&h, "one").await;
    let two = add_slow_to_stop(&h, "two").await;
    assert_eq!(live_children(&h), 2);

    let removed_at = tokio::time::Instant::now();
    reload(&h, vec![keep], &["one", "two"]);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(live_children(&h), 2, "both should still be draining");
    for svc in [one, two] {
        assert!(h.state.registry.get(&svc.name).is_none(), "{}", svc.name);
        assert!(
            TcpStream::connect(("127.0.0.1", svc.port)).await.is_err(),
            "{} still accepts connections",
            svc.name
        );
    }
    wait_until("both to stop", || live_children(&h) == 0).await;
    let took = removed_at.elapsed();
    assert!(took < Duration::from_secs(12), "drained in turn: {took:?}");

    h.cleanup().await;
}

/// Open a raw connection once the proxy is listening. The keep-alive tests
/// watch the connection itself, which a client's pool would hide.
async fn connect(port: u16) -> TcpStream {
    loop {
        tokio::time::sleep(Duration::from_millis(25)).await;
        if let Ok(conn) = TcpStream::connect(("127.0.0.1", port)).await {
            return conn;
        }
    }
}

/// Send a GET that leaves the connection open for another.
async fn send_get(conn: &mut TcpStream, path: &str) {
    let request = format!("GET {path} HTTP/1.1\r\nhost: beta\r\n\r\n");
    conn.write_all(request.as_bytes()).await.unwrap();
}

/// Read until what has arrived ends with `tail`.
async fn read_through(conn: &mut TcpStream, tail: &str) -> String {
    let mut seen = Vec::new();
    while !seen.ends_with(tail.as_bytes()) {
        let n = conn.read_buf(&mut seen).await.unwrap();
        assert_ne!(n, 0, "closed early: {}", String::from_utf8_lossy(&seen));
    }
    String::from_utf8(seen).unwrap()
}

/// Read what is left until the peer closes the connection.
async fn read_to_close(conn: &mut TcpStream) -> String {
    let mut rest = String::new();
    tokio::time::timeout(Duration::from_secs(60), conn.read_to_string(&mut rest))
        .await
        .expect("the proxy should close the connection")
        .unwrap();
    rest
}

/// An idle connection left open would answer its client's next request for
/// the removed supervisor, even after the service is back.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removing_a_service_closes_its_idle_connections() {
    let h = build_harness(vec![minimal_llama_service("keep", 0)]).await;
    let keep = h.state.config.effective().services[0].clone();
    let mut beta = minimal_llama_service("beta", common::free_port());
    beta.private_port = keep.private_port;
    let port = beta.port;

    reload(&h, vec![keep.clone(), beta], &["beta"]);
    let mut conn = connect(port).await;
    send_get(&mut conn, "/health").await;
    let response = read_through(&mut conn, "{}").await;
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");

    reload(&h, vec![keep], &["beta"]);
    assert_eq!(read_to_close(&mut conn).await, "");

    h.cleanup().await;
}

/// The listener's close must not cut off a response that is under way. The
/// test plays the child, which holds its response open across the removal.
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn removing_a_service_lets_a_response_in_flight_finish() {
    let h = build_harness(vec![minimal_llama_service("keep", 0)]).await;
    let keep = h.state.config.effective().services[0].clone();
    let (child, child_port) = common::bind_ephemeral();
    let mut beta = minimal_llama_service("beta", common::free_port());
    beta.private_port = child_port;
    beta.health.http_path = None;
    let port = beta.port;

    reload(&h, vec![keep.clone(), beta], &["beta"]);
    let mut conn = connect(port).await;
    send_get(&mut conn, "/stream").await;
    let (mut upstream, _) = child.accept().await.unwrap();
    read_through(&mut upstream, "\r\n\r\n").await;
    upstream
        .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 10\r\n\r\nfirst")
        .await
        .unwrap();
    read_through(&mut conn, "first").await;

    reload(&h, vec![keep], &["beta"]);
    wait_until("beta to be drained", || {
        h.process_spawner
            .children()
            .iter()
            .all(|c| c.state != FakeProcessState::Running)
    })
    .await;
    upstream.write_all(b"-last").await.unwrap();
    assert_eq!(read_to_close(&mut conn).await, "-last");

    h.cleanup().await;
}
