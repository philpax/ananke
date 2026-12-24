//! Operator-disabled services: the marks that keep a service disabled
//! across daemon restarts until the operator enables it again.
//!
//! A mark belongs to a name, not to a row in `services`. It is found whether
//! that row is in use, retired by a rename, or not there at all.

use ananke_errors::ExpectedError;
use rusqlite::{Connection, OptionalExtension, params};

use crate::Database;

impl Database {
    /// Mark a service as disabled by the operator. Disabling an already
    /// marked service keeps its original timestamp.
    pub async fn mark_service_disabled(
        &self,
        name: &str,
        now_ms: i64,
    ) -> Result<(), ExpectedError> {
        mark(&self.conn.lock(), name, now_ms).map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// Clear a service's disabled mark. Returns whether one existed.
    pub async fn clear_service_disabled(&self, name: &str) -> Result<bool, ExpectedError> {
        let conn = self.conn.lock();
        let n = conn
            .execute("DELETE FROM disabled_services WHERE name = ?1", [name])
            .map_err(|e| self.db_err(e))?;
        Ok(n > 0)
    }

    /// When the operator disabled a service, or `None` if it is not marked.
    pub async fn service_disabled_at(&self, name: &str) -> Result<Option<i64>, ExpectedError> {
        marked_at(&self.conn.lock(), name).map_err(|e| self.db_err(e))
    }
}

/// Mark `name`, unless it is marked already. Returns whether it was not.
pub(crate) fn mark(conn: &Connection, name: &str, disabled_at: i64) -> rusqlite::Result<bool> {
    let n = conn.execute(
        "INSERT INTO disabled_services(name, disabled_at) VALUES (?1, ?2)
         ON CONFLICT(name) DO NOTHING",
        params![name, disabled_at],
    )?;
    Ok(n > 0)
}

pub(crate) fn marked_at(conn: &Connection, name: &str) -> rusqlite::Result<Option<i64>> {
    conn.query_row(
        "SELECT disabled_at FROM disabled_services WHERE name = ?1",
        [name],
        |row| row.get(0),
    )
    .optional()
}

#[cfg(test)]
mod tests {
    use crate::{Database, History, Rename, Renamed};

    /// Apply `(old, new)` renames as at boot, with `in_use` the old names that
    /// are still configured.
    async fn rename(db: &Database, renames: &[(&str, &str)], in_use: &[&str]) -> Vec<Renamed> {
        apply(db, renames, in_use, History::Moves).await
    }

    async fn apply(
        db: &Database,
        renames: &[(&str, &str)],
        in_use: &[&str],
        history: History,
    ) -> Vec<Renamed> {
        let renames: Vec<_> = renames
            .iter()
            .map(|(old_name, new_name)| Rename {
                old_name,
                new_name,
                old_name_in_use: in_use.contains(old_name),
            })
            .collect();
        db.apply_renames(&renames, history, 2).await.unwrap()
    }

    /// The id and the disable that `name` has once it is provisioned.
    async fn provisioned(db: &Database, name: &str) -> (i64, Option<i64>) {
        let id = db.upsert_service(name, 3).await.unwrap();
        (id, db.service_disabled_at(name).await.unwrap())
    }

    #[tokio::test]
    async fn mark_clear_roundtrip_keeps_first_timestamp() {
        let db = Database::open_in_memory().await.unwrap();

        assert_eq!(db.service_disabled_at("demo").await.unwrap(), None);
        db.mark_service_disabled("demo", 10).await.unwrap();
        db.mark_service_disabled("demo", 20).await.unwrap();
        assert_eq!(db.service_disabled_at("demo").await.unwrap(), Some(10));

        assert!(db.clear_service_disabled("demo").await.unwrap());
        assert!(!db.clear_service_disabled("demo").await.unwrap());
        assert_eq!(db.service_disabled_at("demo").await.unwrap(), None);
    }

    #[tokio::test]
    async fn mark_survives_reopen_and_rename() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.sqlite");
        {
            let db = Database::open(&path).await.unwrap();
            db.upsert_service("old", 1).await.unwrap();
            db.mark_service_disabled("old", 10).await.unwrap();
            rename(&db, &[("old", "new")], &[]).await;
        }
        let db = Database::open(&path).await.unwrap();
        assert_eq!(db.service_disabled_at("new").await.unwrap(), Some(10));
    }

    /// Renaming onto a name that already has a row tombstones the old row
    /// and keeps the new id; an operator's disable of either name stays, also
    /// with the old name, in case a service is added under it again.
    #[tokio::test]
    async fn rename_onto_an_existing_name_moves_the_mark() {
        let db = Database::open_in_memory().await.unwrap();
        db.upsert_service("old", 1).await.unwrap();
        db.upsert_service("new", 1).await.unwrap();
        db.mark_service_disabled("old", 10).await.unwrap();
        rename(&db, &[("old", "new")], &[]).await;
        assert_eq!(db.service_disabled_at("new").await.unwrap(), Some(10));
        assert_eq!(db.service_disabled_at("old").await.unwrap(), Some(10));

        // The mark on the new name may be newer than the rename, so a rename
        // from an enabled service does not clear it.
        db.upsert_service("a", 3).await.unwrap();
        db.upsert_service("b", 3).await.unwrap();
        db.mark_service_disabled("b", 10).await.unwrap();
        rename(&db, &[("a", "b")], &[]).await;
        assert_eq!(db.service_disabled_at("b").await.unwrap(), Some(10));
        assert_eq!(db.service_disabled_at("a").await.unwrap(), None);
    }

    /// `migrate_from` stays in the config, so each boot repeats the rename.
    #[tokio::test]
    async fn repeating_a_rename_leaves_a_later_disable_or_enable() {
        let db = Database::open_in_memory().await.unwrap();
        db.upsert_service("old", 1).await.unwrap();
        db.upsert_service("new", 1).await.unwrap();
        rename(&db, &[("old", "new")], &[]).await;

        db.mark_service_disabled("new", 10).await.unwrap();
        rename(&db, &[("old", "new")], &[]).await;
        assert_eq!(db.service_disabled_at("new").await.unwrap(), Some(10));

        db.mark_service_disabled("old", 10).await.unwrap();
        db.clear_service_disabled("new").await.unwrap();
        rename(&db, &[("old", "new")], &[]).await;
        assert_eq!(db.service_disabled_at("new").await.unwrap(), None);
    }

    /// The old name's row has moved away, been retired, or never been there.
    #[tokio::test]
    async fn a_disable_is_found_whatever_became_of_the_row() {
        for (rows, renames) in [
            (&["old"][..], &[("old", "first")][..]),
            (&["old", "first"], &[("old", "first")]),
            (&[], &[]),
        ] {
            let db = Database::open_in_memory().await.unwrap();
            for name in rows {
                db.upsert_service(name, 1).await.unwrap();
            }
            db.mark_service_disabled("old", 10).await.unwrap();
            rename(&db, renames, &[]).await;

            rename(&db, &[("old", "second")], &[]).await;
            assert_eq!(db.service_disabled_at("second").await.unwrap(), Some(10));
            assert_eq!(db.service_disabled_at("old").await.unwrap(), Some(10));
        }
    }

    /// A disable is stored without a row for its name. Such a row would keep
    /// the history of the next service that is renamed to it from moving.
    #[tokio::test]
    async fn a_disable_does_not_stand_in_the_way_of_a_history() {
        let db = Database::open_in_memory().await.unwrap();
        let first = db.upsert_service("chat", 1).await.unwrap();
        let second = db.upsert_service("chat-new", 1).await.unwrap();
        db.mark_service_disabled("chat", 10).await.unwrap();
        rename(&db, &[("chat", "chat-old")], &[]).await;
        rename(&db, &[("chat-new", "chat")], &[]).await;
        assert_eq!(provisioned(&db, "chat-old").await.0, first);
        assert_eq!(provisioned(&db, "chat").await.0, second);

        // A reload carries the disable, and the daemon stops before it gets to
        // provisioning the new name.
        let renamed = [("chat", "third")];
        apply(&db, &renamed, &["chat"], History::Stays).await;
        rename(&db, &renamed, &[]).await;
        assert_eq!(provisioned(&db, "third").await, (second, Some(10)));
    }

    /// `chat` becomes `chat-old`, and `chat-new` becomes `chat`: each row moves.
    /// The name `chat` keeps its disable.
    #[tokio::test]
    async fn a_promotion_moves_both_rows() {
        for disabled in ["chat", "chat-new"] {
            let db = Database::open_in_memory().await.unwrap();
            let old = db.upsert_service("chat", 1).await.unwrap();
            let new = db.upsert_service("chat-new", 1).await.unwrap();
            db.mark_service_disabled(disabled, 10).await.unwrap();

            let renames = [("chat", "chat-old"), ("chat-new", "chat")];
            let outcomes = rename(&db, &renames, &["chat"]).await;
            assert_eq!(outcomes, [Renamed::Moved, Renamed::Moved]);
            let chat_old_mark = (disabled == "chat").then_some(10);
            assert_eq!(provisioned(&db, "chat-old").await, (old, chat_old_mark));
            assert_eq!(provisioned(&db, "chat").await, (new, Some(10)));
        }
    }

    /// Nothing says whether a name that stays in use is still the same service.
    #[tokio::test]
    async fn a_name_that_stays_in_use_keeps_its_disable() {
        for history in [History::Moves, History::Stays] {
            let db = Database::open_in_memory().await.unwrap();
            let id = db.upsert_service("chat", 1).await.unwrap();
            db.mark_service_disabled("chat", 10).await.unwrap();
            apply(&db, &[("chat", "chat-old")], &["chat"], history).await;
            assert_eq!(provisioned(&db, "chat-old").await.1, Some(10));
            assert_eq!(provisioned(&db, "chat").await.1, Some(10));
            // The history went along only at boot.
            let has_history = if history == History::Moves {
                "chat-old"
            } else {
                "chat"
            };
            assert_eq!(provisioned(&db, has_history).await.0, id);
        }
    }

    #[tokio::test]
    async fn every_part_of_a_split_service_is_disabled() {
        for history in [History::Moves, History::Stays] {
            let db = Database::open_in_memory().await.unwrap();
            db.upsert_service("chat", 1).await.unwrap();
            db.mark_service_disabled("chat", 10).await.unwrap();
            apply(&db, &[("chat", "a"), ("chat", "b")], &[], history).await;
            assert_eq!(provisioned(&db, "a").await.1, Some(10));
            assert_eq!(provisioned(&db, "b").await.1, Some(10));
        }
    }

    #[tokio::test]
    async fn a_rename_that_matches_no_service_is_reported() {
        let db = Database::open_in_memory().await.unwrap();
        db.upsert_service("old", 1).await.unwrap();
        let applied = [("old", "new"), ("typo", "other")];
        let outcomes = rename(&db, &applied, &[]).await;
        assert_eq!(outcomes, [Renamed::Moved, Renamed::NotFound]);
        // Once applied, `migrate_from` matches nothing either.
        let outcomes = rename(&db, &applied, &[]).await;
        assert_eq!(outcomes, [Renamed::NotFound, Renamed::NotFound]);
    }
}
