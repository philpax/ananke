-- 0017_service_failures: durable record of why a service went down.
--
-- A start that failed used to leave its reason in the daemon's own log and
-- nowhere else, so the console showed a service that had become idle or
-- disabled for no stated reason. Each failure now lands here as well, and the
-- service detail serves the newest ones.
--
-- kind:            what went wrong; the names of `FailureKind` in ananke-api.
-- message:         the human-readable reason.
-- consequence:     what the daemon did about it, such as disabling the service;
--                  NULL if nothing. Kept apart because it can stop being true
--                  while the reason stays: an operator may enable the service.
-- run_id:          the run whose log ends with both; NULL when no run could be
--                  given one.
-- recovered_at_ms: when the service next became healthy; NULL until it has.
--                  The newest row without one is why the service is down.
--
-- Retention: capped per service at insert time, like `service_restarts`.

CREATE TABLE service_failures (
  failure_id      INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
  service_id      INTEGER NOT NULL REFERENCES services(service_id),
  run_id          INTEGER,
  at_ms           INTEGER NOT NULL,
  kind            TEXT NOT NULL,
  message         TEXT NOT NULL,
  consequence     TEXT,
  recovered_at_ms INTEGER
) STRICT;

CREATE INDEX idx_service_failures_service
  ON service_failures(service_id, at_ms);
