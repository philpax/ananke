//! Installation identity and container launch-intent persistence.
//!
//! The owner UUID isolates this ananke instance from others sharing a
//! container runtime. It is created once (transactionally) before any
//! runtime scan or launch, and every container object is labeled with it.
//!
//! It is bound to the directory the database lives in. A copied database
//! carries the original's UUID and its records of running workloads, and
//! acting on either would stop another daemon's services, so opening a
//! database from a new directory mints a new UUID and drops those records.
//!
//! Launch intents are the durable record written *before* invoking the
//! runtime so a crash in any window leaves enough information to discover
//! and clean up the container object at the next startup.

use std::{
    ffi::OsString,
    os::unix::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
};

use ananke_errors::ExpectedError;
use rusqlite::{Connection, OptionalExtension, params};
use tracing::{info, warn};

use crate::{
    Database,
    models::{ContainerLaunchIntent, RunningService},
};

/// The single mandatory `installation_metadata` row version.
const INSTALLATION_VERSION: i64 = 1;

/// What opening a copied or moved database set aside.
///
/// The records name workloads another installation launched, and that
/// installation may still be running them. They are for telling the operator
/// what was left alone, never for acting on.
#[derive(Debug, Clone)]
pub struct Relocation {
    pub previous_dir: PathBuf,
    pub data_dir: PathBuf,
    /// As stored, so not necessarily a valid UUID.
    pub previous_owner: String,
    pub owner: String,
    pub running: Vec<RunningService>,
    pub intents: Vec<ContainerLaunchIntent>,
}

/// Bind the stored identity to `data_dir`, the canonical directory the
/// database was opened from.
///
/// A stored directory that differs means the database was copied or moved,
/// and the two cannot be told apart, so both are treated as a new
/// installation. The new UUID and the removal of the old records commit
/// together: a crash between them would leave records that startup
/// reconciliation acts on.
///
/// A row with no directory predates the column and adopts this one. A copy
/// made before then looks exactly the same, so the adoption is logged: it is
/// the only sign that two installations may still share an identity.
pub(crate) fn settle_identity(
    conn: &mut Connection,
    data_dir: &Path,
) -> rusqlite::Result<Option<Relocation>> {
    let tx = conn.transaction()?;
    let stored: Option<(String, Option<Vec<u8>>)> = tx
        .query_row(
            "SELECT owner_uuid, data_dir FROM installation_metadata WHERE version = ?1",
            params![INSTALLATION_VERSION],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((previous_owner, previous_dir)) = stored else {
        return Ok(None);
    };
    let current = data_dir.as_os_str().as_bytes();
    let Some(previous_dir) = previous_dir else {
        tx.execute(
            "UPDATE installation_metadata SET data_dir = ?1 WHERE version = ?2",
            params![current, INSTALLATION_VERSION],
        )?;
        tx.commit()?;
        info!(
            data_dir = %data_dir.display(),
            owner = %previous_owner,
            "recorded the data directory of an existing installation, which keeps its identity; if the directory is a copy of another installation's, the two still share it"
        );
        return Ok(None);
    };
    if previous_dir == current {
        return Ok(None);
    }

    let running = tx
        .prepare(&format!(
            "SELECT {} FROM running_services",
            RunningService::COLUMNS
        ))?
        .query_map([], RunningService::from_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let intents = tx
        .prepare(&format!(
            "SELECT {} FROM container_launch_intents ORDER BY intent_id",
            ContainerLaunchIntent::COLUMNS
        ))?
        .query_map([], ContainerLaunchIntent::from_row)?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    tx.execute("DELETE FROM running_services", [])?;
    tx.execute("DELETE FROM container_launch_intents", [])?;
    let owner = uuid::Uuid::new_v4().to_string();
    tx.execute(
        "UPDATE installation_metadata SET owner_uuid = ?1, data_dir = ?2 WHERE version = ?3",
        params![owner, current, INSTALLATION_VERSION],
    )?;
    tx.commit()?;

    let relocation = Relocation {
        previous_dir: PathBuf::from(OsString::from_vec(previous_dir)),
        data_dir: data_dir.to_path_buf(),
        previous_owner,
        owner,
        running,
        intents,
    };
    // Logged here rather than by the caller, because the next open will not
    // see a relocation: a daemon killed before it reported this would never
    // report it at all.
    warn!(
        previous_data_dir = %relocation.previous_dir.display(),
        data_dir = %relocation.data_dir.display(),
        previous_owner = %relocation.previous_owner,
        owner = %relocation.owner,
        "the data directory was copied or moved; this daemon now has its own identity and leaves everything started from the previous directory alone"
    );
    Ok(Some(relocation))
}

impl Database {
    /// What opening this database set aside, if it had been copied or moved.
    /// Returned once, so the operator is told once.
    pub fn take_relocation(&self) -> Option<Relocation> {
        self.relocation.lock().take()
    }

    /// Return the stable owner UUID, creating it once if absent.
    ///
    /// The create-if-missing path is transactional so two concurrent
    /// bootstraps cannot mint two owners. Returns an error (and no owner)
    /// when the stored value is unreadable or corrupt — reconciliation and
    /// launch must be disabled, never guessed.
    pub async fn ensure_owner_uuid(&self) -> Result<String, ExpectedError> {
        let conn = self.conn.lock();
        let existing: Option<String> = conn
            .query_row(
                "SELECT owner_uuid FROM installation_metadata WHERE version = ?1",
                params![INSTALLATION_VERSION],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| self.db_err(e))?;
        if let Some(uuid) = existing {
            validate_owner_uuid(&uuid)?;
            return Ok(uuid);
        }
        let uuid = uuid::Uuid::new_v4().to_string();
        conn.execute(
            "INSERT INTO installation_metadata (version, owner_uuid, data_dir) VALUES (?1, ?2, ?3)",
            params![
                INSTALLATION_VERSION,
                uuid,
                self.data_dir.as_deref().map(|d| d.as_os_str().as_bytes())
            ],
        )
        .map_err(|e| self.db_err(e))?;
        Ok(uuid)
    }

    /// Load the stored owner UUID without creating it. `None` means the row
    /// has not been created yet; an error means the stored value is corrupt.
    pub async fn owner_uuid(&self) -> Result<Option<String>, ExpectedError> {
        let conn = self.conn.lock();
        let value: Option<String> = conn
            .query_row(
                "SELECT owner_uuid FROM installation_metadata WHERE version = ?1",
                params![INSTALLATION_VERSION],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| self.db_err(e))?;
        match value {
            Some(uuid) => {
                validate_owner_uuid(&uuid)?;
                Ok(Some(uuid))
            }
            None => Ok(None),
        }
    }

    /// Insert a durable launch intent *before* any runtime invocation.
    pub async fn insert_launch_intent(
        &self,
        row: &ContainerLaunchIntent,
    ) -> Result<i64, ExpectedError> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO container_launch_intents
                 (service_id, run_id, owner_uuid, workload_kind, runtime,
                  runtime_executable, container_name, labels_json, spec_json,
                  container_id, state, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                row.service_id,
                row.run_id,
                row.owner_uuid,
                row.workload_kind,
                row.runtime,
                row.runtime_executable,
                row.container_name,
                row.labels_json,
                row.spec_json,
                row.container_id,
                row.state,
                row.created_at
            ],
        )
        .map_err(|e| self.db_err(e))?;
        Ok(conn.last_insert_rowid())
    }

    /// Attach a container ID to an existing intent after a successful create.
    pub async fn attach_container_id(
        &self,
        intent_id: i64,
        container_id: &str,
    ) -> Result<(), ExpectedError> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE container_launch_intents SET container_id = ?1, state = 'attached' WHERE intent_id = ?2",
            params![container_id, intent_id],
        )
        .map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// Mark an intent as a reconciliation block (compensating cleanup
    /// failed, so startup reconciliation must resolve it before reprovision).
    pub async fn mark_intent_blocked(&self, intent_id: i64) -> Result<(), ExpectedError> {
        let conn = self.conn.lock();
        conn.execute(
            "UPDATE container_launch_intents SET state = 'blocked' WHERE intent_id = ?1",
            params![intent_id],
        )
        .map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// Delete an intent after its container object has been confirmed
    /// removed.
    pub async fn delete_launch_intent(&self, intent_id: i64) -> Result<(), ExpectedError> {
        let conn = self.conn.lock();
        conn.execute(
            "DELETE FROM container_launch_intents WHERE intent_id = ?1",
            params![intent_id],
        )
        .map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// Every unresolved launch intent for this owner, ordered by id.
    pub async fn list_launch_intents(&self) -> Result<Vec<ContainerLaunchIntent>, ExpectedError> {
        let conn = self.conn.lock();
        let sql = "SELECT intent_id, service_id, run_id, owner_uuid, workload_kind, \
                   runtime, runtime_executable, container_name, labels_json, spec_json, \
                   container_id, state, created_at \
                   FROM container_launch_intents ORDER BY intent_id";
        let mut stmt = conn.prepare(sql).map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map([], ContainerLaunchIntent::from_row)
            .map_err(|e| self.db_err(e))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| self.db_err(e))
    }

    /// Every unresolved launch intent matching `service_id`, used to detect
    /// a blocked service before reprovision.
    pub async fn launch_intents_for_service(
        &self,
        service_id: i64,
    ) -> Result<Vec<ContainerLaunchIntent>, ExpectedError> {
        let conn = self.conn.lock();
        let sql = "SELECT intent_id, service_id, run_id, owner_uuid, workload_kind, \
                   runtime, runtime_executable, container_name, labels_json, spec_json, \
                   container_id, state, created_at \
                   FROM container_launch_intents WHERE service_id = ?1 ORDER BY intent_id";
        let mut stmt = conn.prepare(sql).map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map(params![service_id], ContainerLaunchIntent::from_row)
            .map_err(|e| self.db_err(e))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| self.db_err(e))
    }
}

fn validate_owner_uuid(uuid: &str) -> Result<(), ExpectedError> {
    uuid::Uuid::parse_str(uuid).map_err(|_| {
        ExpectedError::config_unparseable(
            std::path::PathBuf::from("<installation_metadata>"),
            format!("stored owner_uuid `{uuid}` is not a valid UUID"),
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{ffi::OsStr, os::unix::fs::symlink};

    use super::*;

    const ORIGINAL: &str = "/srv/ananke";
    const COPY: &str = "/srv/ananke-dev";

    /// A database in [`ORIGINAL`] with an identity, a native run, a container
    /// run, and an unfinished container launch.
    async fn populated() -> (Database, String) {
        let db = Database::open_in_memory_at(Path::new(ORIGINAL))
            .await
            .unwrap();
        let owner = db.ensure_owner_uuid().await.unwrap();
        let svc = db.upsert_service("demo", 0).await.unwrap();
        let native = RunningService {
            service_id: svc,
            run_id: 1,
            pid: Some(4242),
            spawned_at: 0,
            command_line: "llama-server -m x".into(),
            allocation: "{}".into(),
            state: "running".into(),
            workload_kind: Some("process".into()),
            runtime: None,
            container_name: None,
            container_id: None,
            runtime_executable: None,
        };
        db.insert_running(&native).await.unwrap();
        db.insert_running(&RunningService {
            run_id: 2,
            pid: None,
            workload_kind: Some("container".into()),
            runtime: Some("docker".into()),
            container_name: Some("ananke-demo-2".into()),
            container_id: Some("c2".into()),
            ..native
        })
        .await
        .unwrap();
        db.insert_launch_intent(&ContainerLaunchIntent {
            intent_id: 0,
            service_id: svc,
            run_id: 3,
            owner_uuid: owner.clone(),
            workload_kind: "container".into(),
            runtime: "docker".into(),
            runtime_executable: "docker".into(),
            container_name: "ananke-demo-3".into(),
            labels_json: "{}".into(),
            spec_json: "{}".into(),
            container_id: None,
            state: "intent".into(),
            created_at: 0,
        })
        .await
        .unwrap();
        (db, owner)
    }

    fn stored_dir(db: &Database) -> Option<Vec<u8>> {
        db.with_connection(|conn| {
            conn.query_row("SELECT data_dir FROM installation_metadata", [], |row| {
                row.get(0)
            })
        })
        .unwrap()
    }

    #[tokio::test]
    async fn the_same_directory_keeps_the_identity_and_the_records() {
        let (db, owner) = populated().await;

        let restarted = db.copy_in_memory_to(Path::new(ORIGINAL)).await.unwrap();

        assert!(restarted.take_relocation().is_none());
        assert_eq!(restarted.ensure_owner_uuid().await.unwrap(), owner);
        assert_eq!(restarted.list_running().await.unwrap().len(), 2);
        assert_eq!(restarted.list_launch_intents().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn another_directory_gets_a_new_identity_and_no_records() {
        let (db, owner) = populated().await;

        let copy = db.copy_in_memory_to(Path::new(COPY)).await.unwrap();

        let minted = copy.owner_uuid().await.unwrap().unwrap();
        assert_ne!(minted, owner);
        assert!(copy.list_running().await.unwrap().is_empty());
        assert!(copy.list_launch_intents().await.unwrap().is_empty());

        let relocation = copy.take_relocation().expect("the copy is reported");
        assert_eq!(relocation.previous_dir, Path::new(ORIGINAL));
        assert_eq!(relocation.data_dir, Path::new(COPY));
        assert_eq!(relocation.previous_owner, owner);
        assert_eq!(relocation.owner, minted);
        assert_eq!(relocation.running.len(), 2);
        assert_eq!(relocation.intents.len(), 1);
        assert!(copy.take_relocation().is_none(), "reported once");

        // The new identity belongs to the new directory from here on.
        let restarted = copy.copy_in_memory_to(Path::new(COPY)).await.unwrap();
        assert!(restarted.take_relocation().is_none());
        assert_eq!(restarted.ensure_owner_uuid().await.unwrap(), minted);
    }

    /// They are what an operator decided, not records of something running, and
    /// a copy on the same machine shares the memory that is reserved.
    #[tokio::test]
    async fn a_copy_keeps_the_operators_disables_and_reservations() {
        let (db, _) = populated().await;
        db.mark_service_disabled("demo", 5).await.unwrap();
        let devices = [("gpu:0".to_string(), 1024)].into();
        db.insert_manual_reservation(Some("train"), 5, &devices)
            .await
            .unwrap();

        let copy = db.copy_in_memory_to(Path::new(COPY)).await.unwrap();

        assert!(copy.take_relocation().is_some());
        assert_eq!(copy.service_disabled_at("demo").await.unwrap(), Some(5));
        let kept = copy.list_manual_reservations().await.unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].label.as_deref(), Some("train"));
        assert_eq!(kept[0].devices, devices);
    }

    #[tokio::test]
    async fn an_identity_without_a_directory_adopts_the_current_one() {
        let (db, owner) = populated().await;
        db.with_connection(|conn| {
            conn.execute("UPDATE installation_metadata SET data_dir = NULL", [])
        })
        .unwrap();

        let upgraded = db.copy_in_memory_to(Path::new(ORIGINAL)).await.unwrap();

        assert!(upgraded.take_relocation().is_none());
        assert_eq!(upgraded.ensure_owner_uuid().await.unwrap(), owner);
        assert_eq!(upgraded.list_running().await.unwrap().len(), 2);
        assert_eq!(stored_dir(&upgraded).as_deref(), Some(ORIGINAL.as_bytes()));

        let copy = upgraded.copy_in_memory_to(Path::new(COPY)).await.unwrap();
        assert!(copy.take_relocation().is_some());
    }

    #[tokio::test]
    async fn clearing_the_identity_separates_copies_that_share_one() {
        // The remedy documented in docs/configuration.md and the changelog, for
        // copies made before directories were recorded. Nothing here can tell
        // those apart, so the copied records have to go by hand as well.
        let (db, owner) = populated().await;
        db.with_connection(|conn| {
            conn.execute_batch(
                "DELETE FROM installation_metadata;
                 DELETE FROM running_services;
                 DELETE FROM container_launch_intents;",
            )
        })
        .unwrap();

        let copy = db.copy_in_memory_to(Path::new(COPY)).await.unwrap();

        assert!(copy.take_relocation().is_none());
        assert_ne!(copy.ensure_owner_uuid().await.unwrap(), owner);
        assert_eq!(stored_dir(&copy).as_deref(), Some(COPY.as_bytes()));
        assert!(copy.list_running().await.unwrap().is_empty());
        assert!(copy.list_launch_intents().await.unwrap().is_empty());
        assert_eq!(
            copy.resolve_service_id("demo").await.unwrap(),
            db.resolve_service_id("demo").await.unwrap(),
            "the service and its history survive"
        );
    }

    #[tokio::test]
    async fn a_corrupt_identity_is_replaced_in_a_copy() {
        // Refusing a corrupt UUID protects the containers this installation
        // labelled. A copy has none.
        let (db, _) = populated().await;
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE installation_metadata SET owner_uuid = 'not-a-uuid'",
                [],
            )
        })
        .unwrap();

        let copy = db.copy_in_memory_to(Path::new(COPY)).await.unwrap();

        assert!(copy.owner_uuid().await.unwrap().is_some());
        assert_eq!(copy.take_relocation().unwrap().previous_owner, "not-a-uuid");
    }

    #[tokio::test]
    async fn directories_that_are_not_utf8_stay_distinct() {
        // Both of these become the same string under a lossy conversion.
        let first = Path::new(OsStr::from_bytes(b"/srv/\xfe"));
        let second = Path::new(OsStr::from_bytes(b"/srv/\xff"));
        let db = Database::open_in_memory_at(first).await.unwrap();
        let owner = db.ensure_owner_uuid().await.unwrap();

        let restarted = db.copy_in_memory_to(first).await.unwrap();
        assert_eq!(restarted.ensure_owner_uuid().await.unwrap(), owner);
        let copy = db.copy_in_memory_to(second).await.unwrap();
        assert_eq!(copy.take_relocation().unwrap().previous_dir, first);
    }

    // The next two need a real directory: what they check is how a path
    // resolves on disk.

    #[tokio::test]
    async fn a_symlink_is_the_directory_it_points_to() {
        let root = tempfile::tempdir().unwrap();
        let real = root.path().join("real");
        let link = root.path().join("link");
        std::fs::create_dir(&real).unwrap();
        symlink(&real, &link).unwrap();
        let owner = {
            let db = Database::open(&real.join("ananke.sqlite")).await.unwrap();
            db.ensure_owner_uuid().await.unwrap()
        };

        {
            let db = Database::open(&link.join("ananke.sqlite")).await.unwrap();
            assert!(db.take_relocation().is_none());
            assert_eq!(db.ensure_owner_uuid().await.unwrap(), owner);
        }

        // The link now leads to a copy, though the configured path is the same.
        let copy = root.path().join("copy");
        std::fs::create_dir(&copy).unwrap();
        std::fs::copy(real.join("ananke.sqlite"), copy.join("ananke.sqlite")).unwrap();
        std::fs::remove_file(&link).unwrap();
        symlink(&copy, &link).unwrap();
        let db = Database::open(&link.join("ananke.sqlite")).await.unwrap();
        assert!(db.take_relocation().is_some());
        assert_ne!(db.ensure_owner_uuid().await.unwrap(), owner);
    }

    #[tokio::test]
    async fn a_linked_database_file_resolves_the_same_before_and_after_it_exists() {
        let root = tempfile::tempdir().unwrap();
        let elsewhere = root.path().join("elsewhere");
        std::fs::create_dir(&elsewhere).unwrap();
        let path = root.path().join("ananke.sqlite");
        symlink(elsewhere.join("ananke.sqlite"), &path).unwrap();
        let owner = {
            let db = Database::open(&path).await.unwrap();
            db.ensure_owner_uuid().await.unwrap()
        };

        let db = Database::open(&path).await.unwrap();
        assert!(db.take_relocation().is_none());
        assert_eq!(db.ensure_owner_uuid().await.unwrap(), owner);
    }

    #[tokio::test]
    async fn a_path_that_cannot_be_resolved_does_not_open() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("ananke.sqlite");
        symlink(&path, &path).unwrap();
        assert!(Database::open(&path).await.is_err());
        assert!(crate::canonical_dir(&path).is_err());
    }

    #[tokio::test]
    async fn owner_identity_created_once() {
        let db = Database::open_in_memory().await.unwrap();
        assert!(db.owner_uuid().await.unwrap().is_none());

        let first = db.ensure_owner_uuid().await.unwrap();
        // Minting a second owner would make every container this
        // installation already labelled look foreign to it.
        for _ in 0..3 {
            assert_eq!(db.ensure_owner_uuid().await.unwrap(), first);
        }
        assert_eq!(db.owner_uuid().await.unwrap().as_deref(), Some(&*first));
    }

    #[tokio::test]
    async fn owner_identity_survives_database_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ananke.db");

        let first = {
            let db = Database::open(&path).await.unwrap();
            db.ensure_owner_uuid().await.unwrap()
        };
        let db = Database::open(&path).await.unwrap();
        assert_eq!(db.owner_uuid().await.unwrap().as_deref(), Some(&*first));
        assert_eq!(db.ensure_owner_uuid().await.unwrap(), first);
    }

    #[tokio::test]
    async fn corrupt_owner_identity_is_an_error_not_a_new_owner() {
        let db = Database::open_in_memory().await.unwrap();
        db.ensure_owner_uuid().await.unwrap();
        {
            let conn = db.conn.lock();
            conn.execute(
                "UPDATE installation_metadata SET owner_uuid = 'not-a-uuid'",
                [],
            )
            .unwrap();
        }
        // Both paths must refuse: minting a replacement would orphan every
        // container already labelled with the real owner.
        assert!(db.owner_uuid().await.is_err());
        assert!(db.ensure_owner_uuid().await.is_err());
    }
}
