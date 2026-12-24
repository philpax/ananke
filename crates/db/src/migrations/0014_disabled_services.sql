-- 0014_disabled_services: operator-disabled services.
--
-- A row marks a service the operator disabled, so it stays disabled across
-- daemon and host restarts until the operator enables it again. Automatic
-- disables (OOM, crash loops, restart caps) are not recorded here; they clear
-- on restart. Keyed by name, because a disable stays with its name whatever
-- becomes of the row in `services`, and storing one must not create such a row:
-- it would keep another service's history from moving to that name.

CREATE TABLE disabled_services (
    name        TEXT PRIMARY KEY,
    disabled_at INTEGER NOT NULL
) STRICT;
