-- Version 4: idempotency keys are reserved before a request runs and completed after.
--
-- completed_at: NULL while the first request with this key is still running; a duplicate
--               arriving meanwhile is told so instead of running a second time. Set when
--               the response is stored; from then on duplicates get that response back.
ALTER TABLE idempotency_keys ADD COLUMN completed_at TEXT;
