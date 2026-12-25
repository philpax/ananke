//! Why services went down: a capped history per service, and which of its
//! failures the service has recovered from since.

use ananke_errors::ExpectedError;
use rusqlite::{OptionalExtension, params};

use crate::{Database, models::ServiceFailure};

/// Per-service cap on persisted failures, enforced at insert time.
const SERVICE_FAILURE_CAP: u32 = 50;

impl Database {
    /// Persist one failure and prune the service's history to the newest
    /// [`SERVICE_FAILURE_CAP`] rows.
    pub async fn insert_service_failure(&self, row: &ServiceFailure) -> Result<(), ExpectedError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction().map_err(|e| self.db_err(e))?;
        tx.execute(
            "INSERT INTO service_failures (service_id, run_id, at_ms, kind, message, consequence)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                row.service_id,
                row.run_id,
                row.at_ms,
                row.kind.as_str(),
                row.message,
                row.consequence,
            ],
        )
        .and_then(|_| {
            tx.execute(
                "DELETE FROM service_failures
                 WHERE service_id = ?1
                   AND failure_id NOT IN (
                       SELECT failure_id FROM service_failures
                       WHERE service_id = ?1
                       ORDER BY at_ms DESC, failure_id DESC
                       LIMIT ?2
                   )",
                params![row.service_id, SERVICE_FAILURE_CAP],
            )
        })
        .and_then(|_| tx.commit())
        .map_err(|e| self.db_err(e))
    }

    /// Note that the service is healthy, which settles every failure so far.
    pub async fn mark_service_recovered(
        &self,
        service_id: i64,
        now_ms: i64,
    ) -> Result<(), ExpectedError> {
        self.conn
            .lock()
            .execute(
                "UPDATE service_failures SET recovered_at_ms = ?2
                 WHERE service_id = ?1 AND recovered_at_ms IS NULL",
                params![service_id, now_ms],
            )
            .map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// The newest failure the service has not recovered from.
    pub async fn unresolved_service_failure(
        &self,
        service_id: i64,
    ) -> Result<Option<ServiceFailure>, ExpectedError> {
        let sql = format!(
            "SELECT {} FROM service_failures
             WHERE service_id = ?1 AND recovered_at_ms IS NULL
             ORDER BY at_ms DESC, failure_id DESC
             LIMIT 1",
            ServiceFailure::COLUMNS
        );
        self.conn
            .lock()
            .query_row(&sql, [service_id], ServiceFailure::from_row)
            .optional()
            .map_err(|e| self.db_err(e))
    }

    /// The failures within a time window, oldest first, each with the name of
    /// its service. `service_id` narrows them to one. A removed service's are
    /// included.
    pub async fn query_service_failures(
        &self,
        service_id: Option<i64>,
        since_ms: i64,
        until_ms: i64,
    ) -> Result<Vec<(String, ServiceFailure)>, ExpectedError> {
        // `from_row` reads by position, so the name comes after its columns.
        let sql = format!(
            "SELECT {},
                    (SELECT name FROM services s WHERE s.service_id = f.service_id) AS service
             FROM service_failures f
             WHERE at_ms >= ?1 AND at_ms <= ?2 AND (?3 IS NULL OR service_id = ?3)
             ORDER BY at_ms ASC, failure_id ASC",
            ServiceFailure::COLUMNS
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql).map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map(params![since_ms, until_ms, service_id], |row| {
                Ok((row.get("service")?, ServiceFailure::from_row(row)?))
            })
            .map_err(|e| self.db_err(e))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| self.db_err(e))
    }

    /// The newest failures of a service, most recent first.
    pub async fn recent_service_failures(
        &self,
        service_id: i64,
        limit: u32,
    ) -> Result<Vec<ServiceFailure>, ExpectedError> {
        let sql = format!(
            "SELECT {} FROM service_failures
             WHERE service_id = ?1
             ORDER BY at_ms DESC, failure_id DESC
             LIMIT ?2",
            ServiceFailure::COLUMNS
        );
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(&sql).map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map(params![service_id, limit], ServiceFailure::from_row)
            .map_err(|e| self.db_err(e))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| self.db_err(e))
    }
}

#[cfg(test)]
mod tests {
    use ananke_api::shared::FailureKind;

    use super::*;

    fn failure(service_id: i64, at_ms: i64) -> ServiceFailure {
        ServiceFailure {
            service_id,
            run_id: Some(at_ms),
            at_ms,
            kind: FailureKind::HealthTimeout,
            message: format!("failure {at_ms}"),
            consequence: (at_ms % 2 == 0).then(|| "disabled".into()),
        }
    }

    async fn unresolved_at(db: &Database, service_id: i64) -> Option<i64> {
        db.unresolved_service_failure(service_id)
            .await
            .unwrap()
            .map(|f| f.at_ms)
    }

    #[tokio::test]
    async fn a_recovery_settles_only_the_service_it_names() {
        let db = Database::open_in_memory().await.unwrap();
        let a = db.upsert_service("a", 0).await.unwrap();
        let b = db.upsert_service("b", 0).await.unwrap();
        for id in [a, b] {
            for at in [1, 2] {
                db.insert_service_failure(&failure(id, at)).await.unwrap();
            }
        }
        assert_eq!(unresolved_at(&db, a).await, Some(2));

        db.mark_service_recovered(a, 3).await.unwrap();
        assert_eq!(unresolved_at(&db, a).await, None);
        assert_eq!(unresolved_at(&db, b).await, Some(2));
        assert_eq!(
            db.recent_service_failures(a, 10).await.unwrap(),
            [failure(a, 2), failure(a, 1)],
            "a settled failure stays in the history"
        );

        db.insert_service_failure(&failure(a, 4)).await.unwrap();
        assert_eq!(unresolved_at(&db, a).await, Some(4));
    }

    #[tokio::test]
    async fn a_window_holds_both_its_ends_and_can_name_one_service() {
        let db = Database::open_in_memory().await.unwrap();
        let a = db.upsert_service("a", 0).await.unwrap();
        let b = db.upsert_service("b", 0).await.unwrap();
        for (id, at) in [(a, 5), (a, 1), (b, 3), (a, 2), (b, 4)] {
            db.insert_service_failure(&failure(id, at)).await.unwrap();
        }
        let found = async |service_id| {
            let rows = db.query_service_failures(service_id, 2, 4).await.unwrap();
            rows.into_iter()
                .map(|(service, f)| (service, f.at_ms))
                .collect::<Vec<_>>()
        };

        let of = |service: &str, at_ms: i64| (service.to_string(), at_ms);
        assert_eq!(found(None).await, [of("a", 2), of("b", 3), of("b", 4)]);
        assert_eq!(found(Some(a)).await, [of("a", 2)]);
    }

    #[tokio::test]
    async fn the_history_keeps_the_newest_failures() {
        let db = Database::open_in_memory().await.unwrap();
        let a = db.upsert_service("a", 0).await.unwrap();
        let b = db.upsert_service("b", 0).await.unwrap();
        db.insert_service_failure(&failure(b, 1)).await.unwrap();
        let cap = i64::from(SERVICE_FAILURE_CAP);
        for at in 1..=cap + 5 {
            db.insert_service_failure(&failure(a, at)).await.unwrap();
        }

        let kept = db.recent_service_failures(a, u32::MAX).await.unwrap();
        assert_eq!(kept.len() as i64, cap);
        assert_eq!(kept.first().unwrap().at_ms, cap + 5);
        assert_eq!(kept.last().unwrap().at_ms, 6);
        assert_eq!(db.recent_service_failures(b, 10).await.unwrap().len(), 1);
    }
}
