-- Council runs, agent outputs, and the citation gate as a database constraint.
--
-- claim_citation.reg_node_id is a foreign key into reg_node. That single line
-- is the strongest version of the project's central idea: an agent that invents
-- a provision cannot persist the claim, because there is no row to reference.
-- The application-level gate in council/agents.py rejects these earlier and
-- counts them; this is the wall behind it, and it cannot be bypassed by a bug
-- in the application.

BEGIN;

CREATE TABLE council_run (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id          uuid NOT NULL REFERENCES organization(id) ON DELETE CASCADE,
    complaint_id    uuid NOT NULL REFERENCES complaint(id) ON DELETE CASCADE,
    status          text NOT NULL DEFAULT 'queued'
                    CHECK (status IN ('queued', 'running', 'complete', 'failed')),
    -- Which inputs were unavailable. A degraded run is a first-class outcome,
    -- not an error to be hidden: the brief marks the hole and confidence drops.
    unavailable     text[] NOT NULL DEFAULT '{}',
    disposition     text,
    predicted_outcome text CHECK (predicted_outcome IN ('relief', 'explanation')),
    confidence      numeric(3,2) CHECK (confidence BETWEEN 0 AND 1),
    -- Pins what produced the result, so an old brief stays explainable after a
    -- model swap.
    model_versions  jsonb NOT NULL DEFAULT '{}'::jsonb,
    token_ledger    jsonb NOT NULL DEFAULT '{}'::jsonb,
    cost_usd        numeric(10,6) NOT NULL DEFAULT 0,
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz
);

CREATE INDEX council_run_complaint_idx ON council_run (complaint_id);
CREATE INDEX council_run_org_idx       ON council_run (org_id, started_at DESC);

ALTER TABLE council_run ENABLE ROW LEVEL SECURITY;
ALTER TABLE council_run FORCE ROW LEVEL SECURITY;

CREATE POLICY council_run_org_read ON council_run
    FOR SELECT USING (org_id = current_org_id());
CREATE POLICY council_run_org_insert ON council_run
    FOR INSERT WITH CHECK (org_id = current_org_id());
CREATE POLICY council_run_org_update ON council_run
    FOR UPDATE USING (org_id = current_org_id())
             WITH CHECK (org_id = current_org_id());


CREATE TABLE agent_output (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id      uuid NOT NULL REFERENCES council_run(id) ON DELETE CASCADE,
    agent       text NOT NULL,
    -- A failed agent is a row saying so, never an absent row and never a
    -- fabricated substitute.
    status      text NOT NULL CHECK (status IN ('ok', 'failed', 'skipped')),
    payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
    error       text,
    attempts    int NOT NULL DEFAULT 1,
    latency_ms  numeric(12,2) NOT NULL DEFAULT 0,
    tokens_in   int NOT NULL DEFAULT 0,
    tokens_out  int NOT NULL DEFAULT 0,
    UNIQUE (run_id, agent)
);

ALTER TABLE agent_output ENABLE ROW LEVEL SECURITY;
ALTER TABLE agent_output FORCE ROW LEVEL SECURITY;

CREATE POLICY agent_output_via_run ON agent_output
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM council_run r
                WHERE r.id = agent_output.run_id AND r.org_id = current_org_id())
    );
CREATE POLICY agent_output_insert ON agent_output
    FOR INSERT WITH CHECK (
        EXISTS (SELECT 1 FROM council_run r
                WHERE r.id = agent_output.run_id AND r.org_id = current_org_id())
    );


CREATE TABLE claim_citation (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id       uuid NOT NULL REFERENCES council_run(id) ON DELETE CASCADE,
    agent        text NOT NULL,
    claim_text   text NOT NULL,
    -- THE GATE. NOT NULL plus a foreign key: a claim cannot be stored without
    -- naming a provision that exists.
    reg_node_id  text NOT NULL REFERENCES reg_node(node_id) ON DELETE RESTRICT,
    confidence   numeric(3,2) CHECK (confidence BETWEEN 0 AND 1),
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX claim_citation_run_idx  ON claim_citation (run_id);
CREATE INDEX claim_citation_node_idx ON claim_citation (reg_node_id);

ALTER TABLE claim_citation ENABLE ROW LEVEL SECURITY;
ALTER TABLE claim_citation FORCE ROW LEVEL SECURITY;

CREATE POLICY claim_citation_via_run ON claim_citation
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM council_run r
                WHERE r.id = claim_citation.run_id AND r.org_id = current_org_id())
    );
CREATE POLICY claim_citation_insert ON claim_citation
    FOR INSERT WITH CHECK (
        EXISTS (SELECT 1 FROM council_run r
                WHERE r.id = claim_citation.run_id AND r.org_id = current_org_id())
    );


CREATE POLICY council_run_privileged ON council_run
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

CREATE POLICY agent_output_privileged ON agent_output
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

CREATE POLICY claim_citation_privileged ON claim_citation
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

COMMIT;
