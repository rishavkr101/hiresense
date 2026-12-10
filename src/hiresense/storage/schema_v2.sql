-- Version 2: approval tokens that can't be reused, kept or applied to other content.
--
-- payload_hash: fingerprint of the exact content approved (for a shortlist, its members
--               and provisional list); a save with different content is refused.
-- expires_at:   after this time the token is refused.
-- used_at:      set when the token is redeemed; a token works once.
ALTER TABLE approvals ADD COLUMN payload_hash TEXT;
ALTER TABLE approvals ADD COLUMN expires_at TEXT;
ALTER TABLE approvals ADD COLUMN used_at TEXT;

-- Redeeming looks the approval up by the hash of the token it was given.
CREATE UNIQUE INDEX approvals_by_token_hash ON approvals (token_hash)
    WHERE token_hash IS NOT NULL;
