-- Version 3: the agent's working memory for a run (candidates seen, strategies tried,
-- observations, the draft shortlist), as one versioned JSON document. A paused run is
-- resumed by loading it.
ALTER TABLE runs ADD COLUMN agent_memory TEXT;
