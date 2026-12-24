//! What opening a database logs about the installation's identity.
//!
//! These have a file to themselves because every test in it has to install
//! its subscriber before it logs anything. `tracing` caches whether a log
//! statement is wanted the first time any thread reaches it, so a test with
//! no subscriber could switch a line off for one that is waiting for it.
#![cfg(feature = "test-fakes")]

use std::{io, path::Path, sync::Arc};

use ananke_db::Database;
use parking_lot::Mutex;
use tracing::subscriber::DefaultGuard;

const ORIGINAL: &str = "/srv/ananke";

/// The log lines written on this thread since [`Logs::capture`].
#[derive(Clone, Default)]
struct Logs(Arc<Mutex<Vec<u8>>>);

impl Logs {
    fn capture() -> (Self, DefaultGuard) {
        let logs = Self::default();
        let writer = logs.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        (logs, tracing::subscriber::set_default(subscriber))
    }

    /// Take the lines written so far that mention an identity.
    fn take(&self) -> Vec<String> {
        String::from_utf8(std::mem::take(&mut *self.0.lock()))
            .unwrap()
            .lines()
            .filter(|line| line.contains("identity"))
            .map(str::to_string)
            .collect()
    }
}

impl io::Write for Logs {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn adopting_a_directory_is_logged_once() {
    let (logs, _guard) = Logs::capture();
    // An identity with no directory, as an earlier version left it.
    let earlier = Database::open_in_memory().await.unwrap();
    let owner = earlier.ensure_owner_uuid().await.unwrap();
    assert!(logs.take().is_empty());

    let upgraded = earlier
        .copy_in_memory_to(Path::new(ORIGINAL))
        .await
        .unwrap();

    let lines = logs.take();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("data_dir=/srv/ananke "), "{lines:?}");
    assert!(lines[0].contains(&owner), "{lines:?}");

    upgraded
        .copy_in_memory_to(Path::new(ORIGINAL))
        .await
        .unwrap();
    assert!(logs.take().is_empty());
}
