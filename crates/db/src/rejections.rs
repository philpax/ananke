//! Requests that a service never answered, counted per minute rather than kept
//! one by one: a client that retries in a tight loop makes gigabytes of rows a
//! day. See migration `0018_rejected_requests`.

use ananke_errors::ExpectedError;
use rusqlite::params;

use crate::Database;

/// The span that one row covers. The table is keyed by it, so changing it
/// needs a migration.
const ROW_SPAN_MS: i64 = 60_000;

/// Rejected requests of one service in one bucket of a metrics query.
pub(crate) struct RejectedBucket {
    pub(crate) service: Option<String>,
    pub(crate) bucket_start: i64,
    pub(crate) count: i64,
    pub(crate) errors: i64,
}

/// The requests that one row stands for. Only the first and the last arrival
/// are known, so the others are taken to be evenly spaced between them.
#[derive(Debug, Clone, Copy)]
struct Arrivals {
    count: i64,
    first_ms: i64,
    last_ms: i64,
}

impl Arrivals {
    /// How many came before `t`.
    fn before(self, t: i64) -> i64 {
        if t <= self.first_ms {
            return 0;
        }
        if t > self.last_ms {
            return self.count;
        }
        // The i-th came at `first + i * span / gaps`, so this is the number of
        // `i` for which that is less than `t`. There are at least two of them,
        // and `span` is positive, or one of the cases above applied.
        let span = self.last_ms - self.first_ms;
        let gaps = self.count - 1;
        ((t - self.first_ms) * gaps + span - 1) / span
    }

    /// The buckets that they fall into, within `[since, until]`, as
    /// `(bucket_start, count)`. There are none for a step below 1, which would
    /// never get past the last of them.
    fn buckets(self, since: i64, until: i64, bucket_ms: i64) -> impl Iterator<Item = (i64, i64)> {
        let end = until.saturating_add(1);
        let first_bucket =
            (bucket_ms >= 1).then(|| self.first_ms.max(since) / bucket_ms * bucket_ms);
        std::iter::successors(first_bucket, move |start| start.checked_add(bucket_ms))
            .take_while(move |start| *start < end && *start <= self.last_ms)
            .map(move |start| {
                let from = start.max(since);
                let to = start.saturating_add(bucket_ms).min(end);
                (start, self.before(to) - self.before(from))
            })
            .filter(|(_, count)| *count > 0)
    }
}

impl Database {
    /// Count one request that the service never answered, because it was
    /// turned away first or the service could not be reached.
    pub async fn count_rejected_request(
        &self,
        service_id: i64,
        endpoint: &str,
        status_code: u16,
        at_ms: i64,
    ) -> Result<(), ExpectedError> {
        self.conn
            .lock()
            .execute(
                "INSERT INTO rejected_requests
                     (minute_ms, service_id, endpoint, status_code, count, first_ms, last_ms)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)
                 ON CONFLICT DO UPDATE SET
                     count = count + 1,
                     first_ms = MIN(first_ms, excluded.first_ms),
                     last_ms = MAX(last_ms, excluded.last_ms)",
                params![
                    at_ms / ROW_SPAN_MS * ROW_SPAN_MS,
                    service_id,
                    endpoint,
                    status_code,
                    at_ms
                ],
            )
            .map_err(|e| self.db_err(e))?;
        Ok(())
    }

    /// The rejected requests within `[since_ms, until_ms]`, per service and
    /// bucket. Several entries can be about the same bucket.
    pub(crate) fn rejected_buckets(
        &self,
        service_id: Option<i64>,
        since_ms: i64,
        until_ms: i64,
        bucket_ms: i64,
    ) -> Result<Vec<RejectedBucket>, ExpectedError> {
        let conn = self.conn.lock();
        // `minute_ms` is what the key can search by; the other two bounds are
        // the exact ones.
        let mut stmt = conn
            .prepare(
                "SELECT s.name, r.status_code, r.count, r.first_ms, r.last_ms
                 FROM rejected_requests r
                 LEFT JOIN services s ON s.service_id = r.service_id
                 WHERE r.minute_ms > ?1 - ?4 AND r.minute_ms <= ?2
                   AND r.last_ms >= ?1 AND r.first_ms <= ?2
                   AND (?3 IS NULL OR r.service_id = ?3)",
            )
            .map_err(|e| self.db_err(e))?;
        let rows = stmt
            .query_map(
                params![since_ms, until_ms, service_id, ROW_SPAN_MS],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, i64>(1)?,
                        Arrivals {
                            count: row.get(2)?,
                            first_ms: row.get(3)?,
                            last_ms: row.get(4)?,
                        },
                    ))
                },
            )
            .map_err(|e| self.db_err(e))?;
        let mut out = Vec::new();
        for row in rows {
            let (service, status_code, arrivals) = row.map_err(|e| self.db_err(e))?;
            out.extend(arrivals.buckets(since_ms, until_ms, bucket_ms).map(
                |(bucket_start, count)| RejectedBucket {
                    service: service.clone(),
                    bucket_start,
                    count,
                    errors: if status_code >= 400 { count } else { 0 },
                },
            ));
        }
        Ok(out)
    }

    /// Prune counts of rejected requests from minutes that ended before
    /// `cutoff_ms`.
    pub async fn prune_rejected_requests(&self, cutoff_ms: i64) -> Result<u64, ExpectedError> {
        let n = self
            .conn
            .lock()
            .execute(
                "DELETE FROM rejected_requests WHERE minute_ms <= ?1 - ?2",
                params![cutoff_ms, ROW_SPAN_MS],
            )
            .map_err(|e| self.db_err(e))?;
        Ok(n as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::RequestMetric;

    const CHAT: &str = "/v1/chat/completions";

    async fn db() -> (Database, i64) {
        let db = Database::open_in_memory().await.unwrap();
        let id = db.upsert_service("demo", 0).await.unwrap();
        (db, id)
    }

    fn rows(db: &Database, table: &str) -> i64 {
        db.with_connection(|conn| {
            conn.query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
        })
        .unwrap()
    }

    /// `(bucket_start, request_count, error_count, rejected_count)`.
    async fn query(
        db: &Database,
        since: i64,
        until: i64,
        bucket: i64,
    ) -> Vec<(i64, i64, i64, i64)> {
        db.query_request_metrics(None, since, until, bucket)
            .await
            .unwrap()
            .into_iter()
            .map(|b| {
                assert_eq!(b.service.as_deref(), Some("demo"));
                (
                    b.bucket_start,
                    b.request_count,
                    b.error_count,
                    b.rejected_count,
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn a_minute_of_rejections_is_one_row_per_endpoint_and_status() {
        let (db, id) = db().await;
        for i in 0..6_000 {
            db.count_rejected_request(id, CHAT, 503, 60_000 + i * 10)
                .await
                .unwrap();
        }
        assert_eq!(rows(&db, "rejected_requests"), 1);
        db.count_rejected_request(id, CHAT, 502, 60_000)
            .await
            .unwrap();
        db.count_rejected_request(id, "/v1/completions", 503, 60_000)
            .await
            .unwrap();
        db.count_rejected_request(id, CHAT, 503, 120_000)
            .await
            .unwrap();
        assert_eq!(rows(&db, "rejected_requests"), 4);
        assert_eq!(rows(&db, "request_metrics"), 0);
        assert_eq!(
            query(&db, 0, 200_000, 60_000).await,
            [(60_000, 6_002, 6_002, 6_002), (120_000, 1, 1, 1)]
        );
    }

    /// The five-minute chart has ten-second buckets. A steady rate has to look
    /// steady in it, and a range that starts in the middle of a minute must not
    /// lose the rest of that minute.
    #[tokio::test]
    async fn short_buckets_and_uneven_ranges_keep_the_rate() {
        let (db, id) = db().await;
        for at in (60_000..120_000).step_by(100) {
            db.count_rejected_request(id, CHAT, 503, at).await.unwrap();
        }
        let steady: Vec<_> = (6..12).map(|i| (i * 10_000, 100, 100, 100)).collect();
        assert_eq!(query(&db, 0, 200_000, 10_000).await, steady);
        assert_eq!(
            query(&db, 90_000, 200_000, 60_000).await,
            [(60_000, 300, 300, 300)]
        );
        assert_eq!(
            query(&db, 0, 89_999, 60_000).await,
            [(60_000, 300, 300, 300)]
        );
        assert_eq!(
            query(&db, 95_000, 104_999, 10_000).await,
            [(90_000, 50, 50, 50), (100_000, 50, 50, 50)]
        );
        assert!(query(&db, 120_000, 200_000, 10_000).await.is_empty());
    }

    /// One or two of them are placed exactly.
    #[tokio::test]
    async fn a_lone_rejection_stays_where_it_was() {
        let (db, id) = db().await;
        for at in [61_234, 118_000] {
            db.count_rejected_request(id, CHAT, 503, at).await.unwrap();
        }
        assert_eq!(
            query(&db, 0, 200_000, 1_000).await,
            [(61_000, 1, 1, 1), (118_000, 1, 1, 1)]
        );
        assert_eq!(
            query(&db, 61_235, 118_000, 1_000).await,
            [(118_000, 1, 1, 1)]
        );
        assert_eq!(
            query(&db, 61_234, 117_999, 1_000).await,
            [(61_000, 1, 1, 1)]
        );
        assert_eq!(query(&db, 0, i64::MAX, i64::MAX).await, [(0, 2, 2, 2)]);
    }

    /// Anything else would never reach the end, or divide by zero.
    #[test]
    fn a_step_below_one_yields_nothing() {
        let arrivals = Arrivals {
            count: 3,
            first_ms: 1_000,
            last_ms: 2_000,
        };
        for step in [0, -1, i64::MIN] {
            assert_eq!(arrivals.buckets(0, 10_000, step).next(), None, "{step}");
        }
        assert_eq!(arrivals.buckets(0, 10_000, i64::MAX).count(), 1);
    }

    #[tokio::test]
    async fn they_join_the_answered_requests_of_their_bucket() {
        let (db, id) = db().await;
        let answered = |timestamp_ms, status_code| RequestMetric {
            metric_id: 0,
            service_id: id,
            run_id: Some(1),
            timestamp_ms,
            endpoint: CHAT.into(),
            model: "demo".into(),
            prompt_tokens: Some(10),
            completion_tokens: Some(20),
            prompt_eval_tokens: None,
            duration_ms: Some(1_000),
            ttft_ms: None,
            prompt_ms: None,
            predicted_ms: None,
            draft_tokens: None,
            draft_tokens_accepted: None,
            status_code,
        };
        for row in [answered(1_000, 200), answered(130_000, 500)] {
            db.insert_request_metric(&row).await.unwrap();
        }
        for at in [2_000, 3_000, 70_000] {
            db.count_rejected_request(id, CHAT, 503, at).await.unwrap();
        }
        assert_eq!(
            query(&db, 0, 200_000, 60_000).await,
            [(0, 3, 2, 2), (60_000, 1, 1, 1), (120_000, 1, 1, 0)]
        );
        let first = &db
            .query_request_metrics(Some(id), 0, 59_999, 60_000)
            .await
            .unwrap()[0];
        assert_eq!(first.answered_count(), 1);
        assert_eq!(first.avg_duration_ms, Some(1_000.0));
        assert_eq!(first.effective_tps, Some(20.0));
    }

    #[tokio::test]
    async fn whole_minutes_are_pruned() {
        let (db, id) = db().await;
        for at in [10_000, 59_000, 60_000] {
            db.count_rejected_request(id, CHAT, 503, at).await.unwrap();
        }
        assert_eq!(db.prune_rejected_requests(59_000).await.unwrap(), 0);
        assert_eq!(db.prune_rejected_requests(60_000).await.unwrap(), 1);
        assert_eq!(rows(&db, "rejected_requests"), 1);
    }
}
