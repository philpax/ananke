//! Service lifecycle rows: create, rename/tombstone, and resolve
//! `services` table entries.

use std::collections::BTreeMap;

use ananke_errors::ExpectedError;
use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::{
    Database,
    disabled::{clear_mark, mark, marked_at},
    models::Service,
};

/// One service's change of name.
#[derive(Debug, Clone, Copy)]
pub struct Rename<'a> {
    pub old_name: &'a str,
    pub new_name: &'a str,
    /// Whether the config still has a service under the old name.
    pub old_name_in_use: bool,
}

/// Whether a rename takes the service's history along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum History {
    /// Move the old name's row, if the new name has none.
    Moves,
    /// Leave the rows where they are: supervisors write under their ids.
    Stays,
}

/// What became of a [`Rename`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Renamed {
    /// No service in the database has the old name.
    NotFound,
    /// The old name's row now has the new name.
    Moved,
    /// The new name has a row of its own. `disabled` is whether the old name's
    /// disable has just been added to it.
    Separate { disabled: bool },
}

impl Database {
    pub async fn upsert_service(&self, name: &str, now_ms: i64) -> Result<i64, ExpectedError> {
        let conn = self.conn.lock();
        service_id_for(&conn, name, now_ms).map_err(|e| self.db_err(e))
    }

    /// Apply `renames` in order and in one transaction, so that a crash can
    /// lose none of their disables. Returns what became of each.
    ///
    /// Only a rename onto a name without a row moves the row, and with it the
    /// history. An operator's disable follows every rename: a service is
    /// disabled afterwards if either of its names was, and only an enable
    /// clears a disable from a name that is still in use. A rename that has
    /// been applied cannot be told from one that has not when both names have
    /// rows, so it may disable a service that the operator has since enabled,
    /// but never the reverse.
    pub async fn apply_renames(
        &self,
        renames: &[Rename<'_>],
        history: History,
        now_ms: i64,
    ) -> Result<Vec<Renamed>, ExpectedError> {
        let mut conn = self.conn.lock();
        apply_renames(&mut conn, renames, history, now_ms).map_err(|e| self.db_err(e))
    }

    /// Resolve a service name to its id, or `None` if no row exists (the
    /// row is matched even when tombstoned — the caller decides what to
    /// do with a soft-deleted hit).
    pub async fn resolve_service_id(&self, name: &str) -> Result<Option<i64>, ExpectedError> {
        let conn = self.conn.lock();
        conn.query_row(
            "SELECT service_id FROM services WHERE name = ?1",
            [name],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .map_err(|e| self.db_err(e))
    }

    /// All services, including tombstones, for retention's per-service cap.
    pub async fn list_services_for_retention(&self) -> Result<Vec<Service>, ExpectedError> {
        let conn = self.conn.lock();
        let sql = format!("SELECT {} FROM services", Service::COLUMNS);
        let mut stmt = conn.prepare(&sql).map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map([], Service::from_row)
            .map_err(|e| self.db_err(e))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| self.db_err(e))
    }
}

fn apply_renames(
    conn: &mut Connection,
    renames: &[Rename<'_>],
    history: History,
    now_ms: i64,
) -> rusqlite::Result<Vec<Renamed>> {
    let tx = conn.transaction()?;
    // The disables whose name has lost its row to a rename in this batch.
    let mut moved: BTreeMap<&str, i64> = BTreeMap::new();
    let mut outcomes = Vec::with_capacity(renames.len());
    for r in renames {
        let old_id = live_service(&tx, r.old_name)?;
        let disabled_at = match old_id {
            Some(id) => marked_at(&tx, id)?,
            // Several services can be split from one.
            None => moved.get(r.old_name).copied(),
        };
        if old_id.is_none() && disabled_at.is_none() {
            outcomes.push(Renamed::NotFound);
            continue;
        }
        if let Some(id) = old_id
            && history == History::Moves
            && !has_row(&tx, r.new_name)?
        {
            tx.execute(
                "UPDATE services SET name = ?1 WHERE service_id = ?2",
                params![r.new_name, id],
            )?;
            moved.extend(disabled_at.map(|at| (r.old_name, at)));
            outcomes.push(Renamed::Moved);
            continue;
        }
        let disabled = match disabled_at {
            Some(at) => mark(&tx, service_id_for(&tx, r.new_name, now_ms)?, at)?,
            None => false,
        };
        outcomes.push(Renamed::Separate { disabled });
    }

    // Last, because an earlier rename may still have needed these names.
    for r in renames {
        if r.old_name_in_use {
            // The name may be the same service still, unless a rename has
            // moved another one's row into it.
            if let Some(at) = moved.get(r.old_name)
                && !has_row(&tx, r.old_name)?
            {
                mark(&tx, service_id_for(&tx, r.old_name, now_ms)?, *at)?;
            }
        } else if let Some(id) = live_service(&tx, r.old_name)? {
            clear_mark(&tx, id)?;
            if history == History::Moves {
                tx.execute(
                    "UPDATE services SET deleted_at = ?1 WHERE service_id = ?2",
                    params![now_ms, id],
                )?;
            }
        }
    }
    tx.commit()?;
    Ok(outcomes)
}

/// The id of the row called `name`, unless it is a tombstone: a service that a
/// rename has already left behind.
fn live_service(tx: &Transaction<'_>, name: &str) -> rusqlite::Result<Option<i64>> {
    tx.query_row(
        "SELECT service_id FROM services WHERE name = ?1 AND deleted_at IS NULL",
        [name],
        |row| row.get(0),
    )
    .optional()
}

fn has_row(tx: &Transaction<'_>, name: &str) -> rusqlite::Result<bool> {
    tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM services WHERE name = ?1)",
        [name],
        |row| row.get(0),
    )
}

/// The id of the row called `name`, creating the row if there is none.
fn service_id_for(conn: &Connection, name: &str, now_ms: i64) -> rusqlite::Result<i64> {
    conn.execute(
        "INSERT INTO services(name, created_at, deleted_at) VALUES (?1, ?2, NULL)
         ON CONFLICT(name) DO UPDATE SET deleted_at = NULL",
        params![name, now_ms],
    )?;
    conn.query_row(
        "SELECT service_id FROM services WHERE name = ?1",
        [name],
        |row| row.get(0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rename a service whose old name has left the config, as at boot.
    async fn rename(db: &Database, old_name: &str, new_name: &str) {
        let rename = Rename {
            old_name,
            new_name,
            old_name_in_use: false,
        };
        db.apply_renames(&[rename], History::Moves, 2000)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn upsert_service_is_idempotent() {
        let db = Database::open_in_memory().await.unwrap();
        let id1 = db.upsert_service("demo", 1000).await.unwrap();
        let id2 = db.upsert_service("demo", 2000).await.unwrap();
        assert_eq!(id1, id2);
    }

    #[tokio::test]
    async fn reparent_renames_when_only_old_exists() {
        let db = Database::open_in_memory().await.unwrap();
        let original = db.upsert_service("old-name", 1000).await.unwrap();
        rename(&db, "old-name", "new-name").await;

        let new_id = db.upsert_service("new-name", 3000).await.unwrap();
        assert_eq!(new_id, original);
    }

    #[tokio::test]
    async fn reparent_tombstones_when_both_exist() {
        let db = Database::open_in_memory().await.unwrap();
        let _old = db.upsert_service("old-name", 1000).await.unwrap();
        let new_before = db.upsert_service("new-name", 1000).await.unwrap();
        rename(&db, "old-name", "new-name").await;

        let new_after = db.upsert_service("new-name", 3000).await.unwrap();
        assert_eq!(new_after, new_before);
        let live = db.list_services_for_retention().await.unwrap();
        let live: Vec<_> = live
            .into_iter()
            .filter(|s| s.deleted_at.is_none())
            .collect();
        let live_names: Vec<_> = live.iter().map(|s| s.name.as_str()).collect();
        assert!(live_names.contains(&"new-name"));
        assert!(!live_names.contains(&"old-name"));
    }
}
