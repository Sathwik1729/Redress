-- Append-only audit log.
--
-- Append-only is enforced by the absence of UPDATE and DELETE policies, not by
-- convention. With RLS forced and only INSERT and SELECT policies present, an
-- attempt to rewrite history affects zero rows -- there is no policy that
-- permits it. A revoked grant can be re-granted by a careless migration; a
-- missing policy fails closed.

BEGIN;

CREATE TABLE audit_log (
    id          bigserial PRIMARY KEY,
    org_id      uuid NOT NULL REFERENCES organization(id) ON DELETE CASCADE,
    actor_id    uuid REFERENCES app_user(id) ON DELETE SET NULL,
    action      text NOT NULL,
    entity      text NOT NULL,
    entity_id   text,
    before      jsonb,
    after       jsonb,
    at          timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX audit_log_org_idx    ON audit_log (org_id, at DESC);
CREATE INDEX audit_log_entity_idx ON audit_log (entity, entity_id);

ALTER TABLE audit_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_log FORCE ROW LEVEL SECURITY;

CREATE POLICY audit_log_org_read ON audit_log
    FOR SELECT USING (org_id = current_org_id());

CREATE POLICY audit_log_append ON audit_log
    FOR INSERT WITH CHECK (org_id = current_org_id());

-- No UPDATE policy. No DELETE policy. Deliberate.

-- The privileged path gets SELECT and INSERT here and nothing more. Every other
-- table grants it FOR ALL, but granting that here would quietly make the
-- append-only guarantee false: a bypass that can rewrite the audit trail is not
-- an audit trail. Migrations do not need to edit history either.
CREATE POLICY audit_log_privileged_read ON audit_log
    FOR SELECT USING (app_is_privileged());

CREATE POLICY audit_log_privileged_append ON audit_log
    FOR INSERT WITH CHECK (app_is_privileged());

COMMIT;
