//! SQLite-backed database. One process-wide [`Arc<Mutex<Connection>>`]
//! per [`Database`]; every query takes the short critical section and
//! returns. Schema is applied on open via the versioned migration chain
//! in [`migrations`], so re-opening an already-provisioned file applies
//! only pending migrations (empty set when up to date).
//!
//! New files use incremental auto-vacuum. Populated legacy files retain their
//! existing auto-vacuum mode, so retention can reclaim deleted pages only when
//! the legacy file already uses incremental auto-vacuum. Changing that mode
//! requires an explicit SQLite rewrite; startup does not perform one implicitly.

mod container;
mod devices;
mod disabled;
mod failures;
#[cfg(target_os = "linux")]
mod lock;
mod metrics;
mod metrics_query;
mod rejections;
mod reservations;
mod restarts;
mod running;
mod service_logs;
mod services;

pub mod logs;
pub mod migrations;
pub mod models;
pub mod pragma;
pub mod retention;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use ananke_errors::ExpectedError;
pub use container::Relocation;
pub use metrics_query::MetricBucket;
use parking_lot::Mutex;
pub use restarts::SpecAcceptance;
use rusqlite::Connection;
pub use service_logs::{LogFilter, LogsAfter};
pub use services::{History, Rename, Renamed};

/// Cloneable database handle. All queries go through the shared
/// `Connection` behind a `parking_lot::Mutex`. Lock durations stay in
/// the microsecond range because SQLite on local disk is fast and
/// nothing holds the lock across `.await` points.
#[derive(Clone)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
    path: PathBuf,
    /// The canonical directory the installation identity is bound to. `None`
    /// for an in-memory database that was given no directory.
    data_dir: Option<PathBuf>,
    relocation: Arc<Mutex<Option<Relocation>>>,
    #[cfg(target_os = "linux")]
    _lock: Option<Arc<lock::DatabaseLock>>,
}

impl Database {
    /// Open the database at `path`, creating it if absent.
    ///
    /// The installation identity is settled here rather than by the caller, so
    /// no handle ever exposes the identity or the workload records of the
    /// installation a database was copied from. A path that cannot be
    /// canonicalised is an error for the same reason: without it, a copy
    /// cannot be recognised.
    pub async fn open(path: &Path) -> Result<Self, ExpectedError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                ExpectedError::database_open_failed(path.to_path_buf(), e.to_string())
            })?;
        }
        let normalized = {
            #[cfg(target_os = "linux")]
            {
                lock::normalize_path(path, false).map_err(|e| {
                    ExpectedError::database_open_failed(path.to_path_buf(), e.to_string())
                })?
            }
            #[cfg(not(target_os = "linux"))]
            {
                path.to_path_buf()
            }
        };
        let is_new =
            !normalized.exists() || normalized.metadata().map(|m| m.len() == 0).unwrap_or(true);
        #[cfg(target_os = "linux")]
        let lock =
            Arc::new(lock::DatabaseLock::acquire(&normalized).map_err(|e| {
                ExpectedError::database_open_failed(normalized.clone(), e.to_string())
            })?);
        let mut conn = Connection::open(&normalized)
            .map_err(|e| ExpectedError::database_open_failed(normalized.clone(), e.to_string()))?;
        pragma::configure_connection(&conn)
            .and_then(|_| pragma::configure_file(&conn, is_new))
            .map_err(|e| ExpectedError::database_open_failed(normalized.clone(), e.to_string()))?;
        migrations::apply_pending(&mut conn, ananke_time::now_unix_ms())
            .map_err(|e| ExpectedError::database_open_failed(normalized.clone(), e.to_string()))?;
        let data_dir = canonical_dir(&normalized)
            .map_err(|e| ExpectedError::database_open_failed(normalized.clone(), e.to_string()))?;
        let relocation = container::settle_identity(&mut conn, &data_dir)
            .map_err(|e| ExpectedError::database_open_failed(normalized.clone(), e.to_string()))?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: normalized,
            data_dir: Some(data_dir),
            relocation: Arc::new(Mutex::new(relocation)),
            #[cfg(target_os = "linux")]
            _lock: Some(lock),
        })
    }

    /// Open a `:memory:` database with the same schema applied. Used by
    /// tests that want a full DB surface without touching disk.
    pub async fn open_in_memory() -> Result<Self, ExpectedError> {
        Connection::open_in_memory()
            .and_then(|conn| Self::from_memory(conn, None))
            .map_err(memory_err)
    }

    /// Open a `:memory:` database as though it were stored in `data_dir`.
    #[cfg(any(test, feature = "test-fakes"))]
    pub async fn open_in_memory_at(data_dir: &Path) -> Result<Self, ExpectedError> {
        Connection::open_in_memory()
            .and_then(|conn| Self::from_memory(conn, Some(data_dir)))
            .map_err(memory_err)
    }

    /// Copy this database into a new `:memory:` one and open the copy as
    /// though it were stored in `data_dir`. The same directory stands in for
    /// a restart, and another one for copying the data directory.
    #[cfg(any(test, feature = "test-fakes"))]
    pub async fn copy_in_memory_to(&self, data_dir: &Path) -> Result<Self, ExpectedError> {
        let copy = || {
            let mut conn = Connection::open_in_memory()?;
            rusqlite::backup::Backup::new(&self.conn.lock(), &mut conn)?.run_to_completion(
                i32::MAX,
                std::time::Duration::ZERO,
                None,
            )?;
            Self::from_memory(conn, Some(data_dir))
        };
        copy().map_err(memory_err)
    }

    fn from_memory(mut conn: Connection, data_dir: Option<&Path>) -> rusqlite::Result<Self> {
        pragma::configure_connection(&conn)?;
        migrations::apply_pending(&mut conn, ananke_time::now_unix_ms())?;
        let relocation = match data_dir {
            Some(dir) => container::settle_identity(&mut conn, dir)?,
            None => None,
        };
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            path: PathBuf::from(":memory:"),
            data_dir: data_dir.map(Path::to_path_buf),
            relocation: Arc::new(Mutex::new(relocation)),
            #[cfg(target_os = "linux")]
            _lock: None,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn with_connection<T>(
        &self,
        f: impl FnOnce(&Connection) -> rusqlite::Result<T>,
    ) -> rusqlite::Result<T> {
        let conn = self.conn.lock();
        f(&conn)
    }

    /// Take the `services` table away, so that every query about a service
    /// fails from now on, as it would with a damaged database.
    #[cfg(any(test, feature = "test-fakes"))]
    pub fn break_services_for_test(&self) {
        self.with_connection(|conn| conn.execute_batch("ALTER TABLE services RENAME TO lost"))
            .unwrap_or_else(|e| panic!("renaming the services table: {e}"));
    }

    fn db_err(&self, e: rusqlite::Error) -> ExpectedError {
        ExpectedError::database_open_failed(self.path.clone(), e.to_string())
    }
}

/// The directory holding the database file, with every symlink resolved,
/// including one at the file itself. The file must exist: resolving a link
/// before its target is created would give a different answer than the next
/// open does.
fn canonical_dir(database: &Path) -> std::io::Result<PathBuf> {
    let file = std::fs::canonicalize(database)?;
    file.parent().map(Path::to_path_buf).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "database path has no parent directory",
        )
    })
}

fn memory_err(e: rusqlite::Error) -> ExpectedError {
    ExpectedError::database_open_failed(PathBuf::from(":memory:"), e.to_string())
}
