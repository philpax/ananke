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

use common::{build_harness, minimal_llama_service, reload, wait_until};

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
