-- 0016_installation_data_dir: bind the installation identity to its directory.
--
-- Copying a data directory copies the owner UUID with it, and two daemons
-- sharing one remove each other's containers. Recording where the UUID was
-- last used is what lets a copy be recognised when it is opened.
--
-- The path is stored as raw bytes, because a Linux path need not be UTF-8 and
-- a lossy conversion could make two different directories compare equal. NULL
-- means the row predates this column; the next open fills it in.

ALTER TABLE installation_metadata ADD COLUMN data_dir BLOB;
