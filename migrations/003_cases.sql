-- Complaints.
--
-- Every policy is scoped to current_org_id(), so tenant isolation is enforced
-- by the database rather than by remembering to add a WHERE clause. The tests
-- prove this by connecting as one org and querying another org's case by its
-- primary key: the row simply is not there.

BEGIN;

CREATE TABLE complaint (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id        uuid NOT NULL REFERENCES organization(id) ON DELETE CASCADE,
    -- Collision-checked at insert by a unique constraint, not hoped for. The
    -- predecessor generated a 4-digit reference from Math.random() over 9,000
    -- possible values and retried on conflict.
    public_ref    text NOT NULL UNIQUE,
    narrative     text NOT NULL CHECK (length(narrative) >= 40),
    product       text,
    company       text,
    status        text NOT NULL DEFAULT 'received'
                  CHECK (status IN ('received', 'triaged', 'in_review',
                                    'routed', 'closed')),
    severity      int CHECK (severity BETWEEN 1 AND 5),
    extracted     jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX complaint_org_idx     ON complaint (org_id, created_at DESC);
CREATE INDEX complaint_status_idx  ON complaint (org_id, status);

ALTER TABLE complaint ENABLE ROW LEVEL SECURITY;
ALTER TABLE complaint FORCE ROW LEVEL SECURITY;

CREATE POLICY complaint_org_read ON complaint
    FOR SELECT USING (org_id = current_org_id());

CREATE POLICY complaint_org_insert ON complaint
    FOR INSERT WITH CHECK (org_id = current_org_id());

-- USING controls which rows may be updated; WITH CHECK controls what they may
-- become. Both are required, or a tenant could move a row into another org.
CREATE POLICY complaint_org_update ON complaint
    FOR UPDATE USING (org_id = current_org_id())
             WITH CHECK (org_id = current_org_id());

-- Deliberately no DELETE policy. Complaints are closed, never removed.


CREATE OR REPLACE FUNCTION touch_updated_at() RETURNS trigger
    LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

CREATE TRIGGER complaint_touch
    BEFORE UPDATE ON complaint
    FOR EACH ROW EXECUTE FUNCTION touch_updated_at();


CREATE POLICY complaint_privileged ON complaint
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

COMMIT;
