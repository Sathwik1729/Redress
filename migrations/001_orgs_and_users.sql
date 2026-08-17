-- Organisations, users, roles, sessions.
--
-- Row-level security is enabled in the same file that creates each table, and
-- never as a later pass. That ordering is the whole point: a table with no
-- policy is unreadable, so an omission fails loudly at the first query instead
-- of silently exposing every tenant's rows. The predecessor project had RLS
-- policies written and nothing enforcing them, because every query ran through
-- a service-role client that bypasses RLS entirely.
--
-- Tenancy is carried by two transaction-local settings, applied per request:
--   app.user_id   the authenticated user
--   app.org_id    their organisation
-- Policies read them via current_setting(..., true), which returns NULL rather
-- than raising when unset -- so an unauthenticated connection sees nothing.

BEGIN;

CREATE TABLE IF NOT EXISTS schema_migration (
    filename    text PRIMARY KEY,
    applied_at  timestamptz NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------- helpers

CREATE OR REPLACE FUNCTION current_org_id() RETURNS uuid
    LANGUAGE sql STABLE AS $$
    SELECT nullif(current_setting('app.org_id', true), '')::uuid
$$;

CREATE OR REPLACE FUNCTION current_user_id() RETURNS uuid
    LANGUAGE sql STABLE AS $$
    SELECT nullif(current_setting('app.user_id', true), '')::uuid
$$;

-- The privileged escape hatch, used by migrations, seeding and corpus loading.
-- Every table carries one FOR ALL policy keyed on this and nothing else, so the
-- entire bypass surface is greppable: `grep -c _privileged migrations/*.sql`.
--
-- Application requests never set it -- api/db.py::session() sets only user_id
-- and org_id, and api/db.py::privileged() is allowlisted by caller and is not
-- imported by any HTTP route.
--
-- PRODUCTION NOTE: a setting is not a security boundary, because anything that
-- can execute SET can flip it. Deployed, this must be paired with database role
-- separation -- an owner role for migrations and a non-owner application role
-- that is subject to RLS. That is not done here because the development
-- Postgres user lacks CREATEROLE; forcing RLS on the owner instead is what
-- keeps the tests honest, since otherwise the owner would be exempt and the
-- cross-tenant tests could not fail.
CREATE OR REPLACE FUNCTION app_is_privileged() RETURNS boolean
    LANGUAGE sql STABLE AS $$
    SELECT coalesce(current_setting('app.privileged', true), '') = 'on'
$$;

-- ---------------------------------------------------------------- tables

CREATE TABLE organization (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    slug        text NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

ALTER TABLE organization ENABLE ROW LEVEL SECURITY;
-- FORCE, because the migration user owns these tables and an owner is exempt
-- from RLS by default. Without it the policies below would be decorative in
-- exactly the environment where they are most likely to be tested.
ALTER TABLE organization FORCE ROW LEVEL SECURITY;

CREATE POLICY org_self_read ON organization
    FOR SELECT USING (id = current_org_id());

CREATE POLICY organization_privileged ON organization
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());



CREATE TABLE app_user (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id         uuid NOT NULL REFERENCES organization(id) ON DELETE CASCADE,
    email          citext NOT NULL,
    password_hash  text NOT NULL,
    is_active      boolean NOT NULL DEFAULT true,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (email)
);

CREATE INDEX app_user_org_idx ON app_user (org_id);

ALTER TABLE app_user ENABLE ROW LEVEL SECURITY;
ALTER TABLE app_user FORCE ROW LEVEL SECURITY;

-- A user can see colleagues in their own organisation and nobody else's. Note
-- there is no policy granting SELECT on password_hash separately: column-level
-- protection is handled by never selecting it outside the auth module.
CREATE POLICY app_user_same_org ON app_user
    FOR SELECT USING (org_id = current_org_id());

CREATE POLICY app_user_privileged ON app_user
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());



CREATE TABLE user_role (
    user_id  uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    role     text NOT NULL CHECK (role IN ('analyst', 'supervisor', 'admin')),
    PRIMARY KEY (user_id, role)
);

ALTER TABLE user_role ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_role FORCE ROW LEVEL SECURITY;

CREATE POLICY user_role_same_org ON user_role
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM app_user u
                WHERE u.id = user_role.user_id AND u.org_id = current_org_id())
    );

CREATE POLICY user_role_privileged ON user_role
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());



-- Sessions store a SHA-256 of the bearer token, never the token. A database
-- dump therefore does not hand over live credentials.
CREATE TABLE user_session (
    token_hash  text PRIMARY KEY,
    user_id     uuid NOT NULL REFERENCES app_user(id) ON DELETE CASCADE,
    issued_at   timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL,
    revoked_at  timestamptz
);

CREATE INDEX user_session_user_idx ON user_session (user_id);

ALTER TABLE user_session ENABLE ROW LEVEL SECURITY;
ALTER TABLE user_session FORCE ROW LEVEL SECURITY;

-- Sessions are looked up before a user context exists, so they are reached
-- only through the privileged auth path. No policy grants access to anyone
-- else, which means an ordinary request cannot enumerate sessions.
CREATE POLICY user_session_self ON user_session
    FOR SELECT USING (user_id = current_user_id());

CREATE POLICY user_session_privileged ON user_session
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());


COMMIT;
