-- 0019_service_failures_at: find failures by time across services.
--
-- `GET /api/failures` asks for a time range, and for every service at once
-- when it is not given one. The index from migration 0017 starts with the
-- service, so it does not help with that.

CREATE INDEX idx_service_failures_at ON service_failures(at_ms);
