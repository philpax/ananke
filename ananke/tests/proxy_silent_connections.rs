//! Integration test: a connection that closes without sending a byte is not
//! worth a warning, whichever side closes it. Clients open spare connections,
//! and removing a service closes them. A connection that sends something that
//! is not HTTP still is.
#![cfg(feature = "test-fakes")]

mod common;

use std::{io::Write, sync::Arc, time::Duration};

use ananke_proxy::{InflightCounter, serve_with_activity};
use parking_lot::Mutex;
use tokio::{io::AsyncWriteExt, net::TcpStream, task::JoinHandle};

/// What the proxy logged at `WARN` or above.
#[derive(Clone, Default)]
struct Warnings(Arc<Mutex<Vec<u8>>>);

impl Write for Warnings {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Warnings {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock()).into_owned()
    }
}

async fn settle() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// Start a proxy that is up and listening on the returned port.
async fn start_proxy() -> (JoinHandle<()>, u16) {
    let port = common::free_port();
    let (shutdown, shutdown_rx) = tokio::sync::watch::channel(false);
    let proxy = tokio::spawn(async move {
        let _shutdown = shutdown;
        let _ = serve_with_activity(
            ([127, 0, 0, 1], port).into(),
            Arc::new(|| Some(1)),
            shutdown_rx,
            Arc::new(|| Box::pin(async { None })),
            InflightCounter::detached(),
            Arc::new(|| {}),
            None,
        )
        .await;
    });
    settle().await;
    (proxy, port)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn only_a_connection_that_spoke_is_worth_a_warning() {
    let warnings = Warnings::default();
    let writer = warnings.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || writer.clone())
        .finish();
    // The proxy's own tasks are spawned on this thread, which is what the
    // default subscriber covers.
    let _logging = tracing::subscriber::set_default(subscriber);

    // The client gives up first.
    let (proxy, port) = start_proxy().await;
    drop(TcpStream::connect(("127.0.0.1", port)).await.unwrap());
    settle().await;
    assert_eq!(warnings.text(), "", "a client that hung up");

    // The listener closes first.
    let silent = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    settle().await;
    proxy.abort();
    settle().await;
    assert_eq!(warnings.text(), "", "a client that was hung up on");
    drop(silent);

    // Not HTTP: this one is a fault, and shows that the log is captured.
    let (proxy, port) = start_proxy().await;
    let mut garbled = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    garbled.write_all(b"\0\0\0\0\r\n\r\n").await.unwrap();
    settle().await;
    assert!(
        warnings.text().contains("conn error"),
        "{warnings:?}",
        warnings = warnings.text()
    );
    proxy.abort();
}
