-- 0018_rejected_requests: how many requests a service never answered.
--
-- A request that is turned away because its service cannot be started, or that
-- cannot reach it, has no duration, tokens, or run to record: only that it
-- happened. A client that retries in a tight loop makes thousands of them a
-- second, so they are counted here rather than given a row each in
-- `request_metrics`.
--
-- One row stands for all the rejections of one service, endpoint, and status
-- within one minute.
--
-- minute_ms:         the start of that minute, in unix milliseconds.
-- count:             how many there were.
-- first_ms, last_ms: when the first and the last of them arrived, so that they
--                    can be put into buckets that are shorter than a minute.
--
-- Retention: pruned with `request_metrics`.

CREATE TABLE rejected_requests (
  minute_ms   INTEGER NOT NULL,
  service_id  INTEGER NOT NULL REFERENCES services(service_id),
  endpoint    TEXT NOT NULL,
  status_code INTEGER NOT NULL,
  count       INTEGER NOT NULL,
  first_ms    INTEGER NOT NULL,
  last_ms     INTEGER NOT NULL,
  PRIMARY KEY (minute_ms, service_id, endpoint, status_code)
) STRICT, WITHOUT ROWID;
