//! Service lifecycle rows: create, rename/tombstone, and resolve
//! `services` table entries.

use std::collections::BTreeSet;

use ananke_errors::ExpectedError;
use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::{
    Database,
    disabled::{mark, marked_at},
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
        conn.execute(
            "INSERT INTO services(name, created_at, deleted_at) VALUES (?1, ?2, NULL)
             ON CONFLICT(name) DO UPDATE SET deleted_at = NULL",
            params![name, now_ms],
        )
        .map_err(|e| self.db_err(e))?;
        conn.query_row(
            "SELECT service_id FROM services WHERE name = ?1",
            [name],
            |row| row.get::<_, i64>(0),
        )
        .map_err(|e| self.db_err(e))
    }

    /// Apply `renames` in order and in one transaction, so that a crash can
    /// lose none of their disables. Returns what became of each.
    ///
    /// Only a rename onto a name without a row moves the row, and with it the
    /// history. An operator's disable is copied across every rename: a service
    /// is disabled afterwards if either of its names was, and each name keeps
    /// its disable until it is enabled.
    ///
    /// Every boot asks for the same renames again. One whose old name has been
    /// retired and whose new name has a row is taken as applied. If the old
    /// name is still in use the two cannot be told apart, so a boot may disable
    /// a service that the operator has since enabled, but never the reverse.
    /// A reload brings each rename only once, so it takes none as applied: the
    /// old name may have a disable and no row yet.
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
    // The names that this batch has disabled, which a later rename in it may
    // start from.
    let mut carried: BTreeSet<&str> = BTreeSet::new();
    let mut outcomes = Vec::with_capacity(renames.len());
    for r in renames {
        let row = row_of(&tx, r.old_name)?;
        let disabled_at = marked_at(&tx, r.old_name)?;
        let has_own_row = row_of(&tx, r.new_name)?.is_some();
        let is_applied = history == History::Moves
            && has_own_row
            && !row.as_ref().is_some_and(|row| row.is_live)
            && !carried.contains(r.old_name);
        if is_applied || (row.is_none() && disabled_at.is_none()) {
            outcomes.push(Renamed::NotFound);
            continue;
        }

        let mut disabled = false;
        if let Some(at) = disabled_at {
            disabled = mark(&tx, r.new_name, at)?;
            carried.insert(r.new_name);
        }
        match row {
            Some(row) if history == History::Moves && !has_own_row => {
                tx.execute(
                    "UPDATE services SET name = ?1 WHERE service_id = ?2",
                    params![r.new_name, row.service_id],
                )?;
                outcomes.push(Renamed::Moved);
            }
            _ => outcomes.push(Renamed::Separate { disabled }),
        }
    }

    // Last, because an earlier rename may still have needed these names.
    for r in renames.iter().filter(|r| !r.old_name_in_use) {
        tx.execute(
            "UPDATE services SET deleted_at = ?1 WHERE name = ?2 AND deleted_at IS NULL",
            params![now_ms, r.old_name],
        )?;
    }
    tx.commit()?;
    Ok(outcomes)
}

struct Row {
    service_id: i64,
    /// Not retired by a rename.
    is_live: bool,
}

fn row_of(tx: &Transaction<'_>, name: &str) -> rusqlite::Result<Option<Row>> {
    tx.query_row(
        "SELECT service_id, deleted_at IS NULL FROM services WHERE name = ?1",
        [name],
        |row| {
            Ok(Row {
                service_id: row.get(0)?,
                is_live: row.get(1)?,
            })
        },
    )
    .optional()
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
