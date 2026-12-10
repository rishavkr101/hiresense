-- HireSense database, schema version 1.
--
-- Applied once, in a single transaction, by storage/database.py. A later change to the
-- schema goes in a new file (schema_v2.sql...) that alters this one; this file is never
-- edited after release, so every existing database can be brought up to date in order.
--
-- Times are ISO 8601 text in UTC. JSON columns hold text written by the repositories.
-- The CHECK constraints repeat the most important model rules, so that a bug in one
-- repository can't store a state the rest of the system assumes is impossible.

-- One run of the agent for one brief: its state, its limits, and what it has spent.
CREATE TABLE runs (
    run_id            TEXT PRIMARY KEY,
    brief_id          TEXT,
    brief_text        TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN (
                          'parsing', 'awaiting_clarification', 'planning', 'acting',
                          'observing', 'reflecting', 'awaiting_requirement_approval',
                          'assessing', 'awaiting_approval', 'stopped_budget', 'saved',
                          'rejected', 'failed')),
    strategy_version  INTEGER NOT NULL DEFAULT 1 CHECK (strategy_version >= 1),
    max_steps         INTEGER NOT NULL CHECK (max_steps > 0),
    max_tokens        INTEGER NOT NULL CHECK (max_tokens > 0),
    max_cost_usd      REAL    NOT NULL CHECK (max_cost_usd > 0),
    step_count        INTEGER NOT NULL DEFAULT 0 CHECK (step_count >= 0),
    tokens_in         INTEGER NOT NULL DEFAULT 0 CHECK (tokens_in >= 0),
    tokens_out        INTEGER NOT NULL DEFAULT 0 CHECK (tokens_out >= 0),
    cost_usd          REAL    NOT NULL DEFAULT 0 CHECK (cost_usd >= 0),
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

-- Human approvals: of a shortlist, or of a change to a must-have. Only a hash of the
-- approval token is stored, so a copy of the database can't be used to approve anything.
CREATE TABLE approvals (
    approval_id   TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    kind          TEXT NOT NULL CHECK (kind IN ('shortlist', 'requirement_change')),
    decision      TEXT NOT NULL CHECK (decision IN ('pending', 'approved', 'rejected')),
    token_hash    TEXT,
    requested_at  TEXT NOT NULL,
    decided_at    TEXT
);

-- Requirements parsed from the brief. A change to a must-have is a new version; it only
-- becomes active once an approval is attached.
CREATE TABLE requirements (
    row_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    requirement_id  TEXT NOT NULL,
    version         INTEGER NOT NULL CHECK (version >= 1),
    kind            TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('active', 'proposed', 'rejected', 'superseded')),
    approval_id     TEXT REFERENCES approvals (approval_id),
    payload         TEXT NOT NULL,  -- the full Requirement as JSON
    created_at      TEXT NOT NULL,
    UNIQUE (run_id, requirement_id, version)
);

-- Clarifying questions asked of the recruiter, and their answers.
CREATE TABLE clarifications (
    clarification_id  TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    question          TEXT NOT NULL,
    answer            TEXT,
    asked_at          TEXT NOT NULL,
    answered_at       TEXT
);

-- The trace: one row per step. LLM columns are all set (an LLM step) or all empty.
CREATE TABLE trace_steps (
    run_id             TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    seq                INTEGER NOT NULL CHECK (seq >= 1),
    recorded_at        TEXT NOT NULL,
    action             TEXT NOT NULL,
    strategy           TEXT,
    input              TEXT NOT NULL,  -- JSON, cleaned: truncated, secrets redacted
    output             TEXT NOT NULL,  -- JSON, cleaned the same way
    decision           TEXT NOT NULL,
    latency_ms         INTEGER NOT NULL CHECK (latency_ms >= 0),
    llm_model          TEXT,
    tokens_in          INTEGER CHECK (tokens_in >= 0),
    tokens_out         INTEGER CHECK (tokens_out >= 0),
    cost_usd           REAL CHECK (cost_usd >= 0),
    served_from_cache  INTEGER CHECK (served_from_cache IN (0, 1)),
    error              TEXT,
    PRIMARY KEY (run_id, seq),
    CHECK (
        (llm_model IS NULL AND tokens_in IS NULL AND tokens_out IS NULL
            AND cost_usd IS NULL AND served_from_cache IS NULL)
        OR
        (llm_model IS NOT NULL AND tokens_in IS NOT NULL AND tokens_out IS NOT NULL
            AND cost_usd IS NOT NULL AND served_from_cache IS NOT NULL)
    )
);

-- Verdicts, one row per decision, never updated. The current verdict for a candidate and
-- a requirement is the row with the highest assessment_row.
CREATE TABLE assessments (
    assessment_row       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id               TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    profile_id           TEXT NOT NULL,
    requirement_id       TEXT NOT NULL,
    requirement_version  INTEGER NOT NULL CHECK (requirement_version >= 1),
    verdict              TEXT NOT NULL CHECK (verdict IN ('met', 'not_met', 'unknown')),
    not_met_reason       TEXT,
    quote                TEXT,
    source_field         TEXT,
    flags                TEXT NOT NULL DEFAULT '[]',  -- JSON array
    decided_by           TEXT NOT NULL CHECK (decided_by IN ('rules', 'llm_second_opinion', 'unchecked')),
    trace_seq            INTEGER,
    recorded_at          TEXT NOT NULL,
    CHECK ((verdict = 'not_met') = (not_met_reason IS NOT NULL)),
    CHECK ((quote IS NULL) = (source_field IS NULL)),
    CHECK (verdict <> 'met' OR quote IS NOT NULL),
    CHECK (decided_by <> 'unchecked' OR verdict = 'unknown')
);
CREATE INDEX assessments_by_candidate
    ON assessments (run_id, profile_id, requirement_id, assessment_row);

-- Recruiter feedback and what it changed (evidence that feedback is applied, not learned).
CREATE TABLE feedback (
    feedback_id  TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    profile_id   TEXT,
    text         TEXT NOT NULL,
    effect       TEXT,  -- JSON: the structured change that was applied
    received_at  TEXT NOT NULL
);

-- Approved shortlists, as saved through the MCP server.
CREATE TABLE shortlists (
    shortlist_id  TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    approval_id   TEXT NOT NULL UNIQUE REFERENCES approvals (approval_id),
    payload       TEXT NOT NULL,  -- JSON
    saved_at      TEXT NOT NULL
);

-- Responses to write requests, by idempotency key, so a repeated request is answered
-- from here instead of being run twice.
CREATE TABLE idempotency_keys (
    idempotency_key  TEXT PRIMARY KEY,
    run_id           TEXT REFERENCES runs (run_id) ON DELETE CASCADE,
    endpoint         TEXT NOT NULL,
    request_hash     TEXT NOT NULL,
    status_code      INTEGER NOT NULL,
    response         TEXT NOT NULL,  -- JSON
    created_at       TEXT NOT NULL
);
