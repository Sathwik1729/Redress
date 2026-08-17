-- The regulation corpus.
--
-- Global and read-only: 12 CFR is the same for every tenant, so this table has
-- no org_id and its policy grants SELECT to any authenticated session. Writes
-- happen only through the ingestion path, which connects as the owner.
--
-- This table is what makes the citation gate real rather than a convention.
-- claim_citation.reg_node_id is a foreign key into it (see 004), so a provision
-- an agent invents cannot be stored at all -- the insert fails. "Hallucination
-- becomes a foreign-key error" is literally true here.

BEGIN;

CREATE TABLE reg_node (
    node_id          text PRIMARY KEY,          -- '1006.14(b)(2)(i)'
    part             text NOT NULL,             -- '1006'
    subpart          text,
    section          text NOT NULL,             -- '1006.14'
    path             text[] NOT NULL DEFAULT '{}',
    citation         text NOT NULL,             -- '12 CFR § 1006.14(b)(2)(i)'
    heading          text NOT NULL DEFAULT '',
    body             text NOT NULL DEFAULT '',
    node_type        text NOT NULL CHECK (node_type IN
                        ('rule', 'definition', 'interpretation', 'appendix')),
    depth            int  NOT NULL DEFAULT 0,
    section_heading  text NOT NULL DEFAULT '',
    -- Self-reference: an official interpretation points at the rule it
    -- construes. The rule states the requirement; the commentary carries the
    -- concrete example that usually answers the consumer's actual question.
    interprets       text REFERENCES reg_node(node_id) ON DELETE SET NULL,
    comment_number   text,
    embed_text       text NOT NULL,
    version_date     date NOT NULL,
    fts              tsvector GENERATED ALWAYS AS (
                        to_tsvector('english', heading || ' ' || body)) STORED
);

CREATE INDEX reg_node_part_idx      ON reg_node (part);
CREATE INDEX reg_node_section_idx   ON reg_node (section);
CREATE INDEX reg_node_interprets_idx ON reg_node (interprets);
CREATE INDEX reg_node_fts_idx       ON reg_node USING gin (fts);

ALTER TABLE reg_node ENABLE ROW LEVEL SECURITY;
ALTER TABLE reg_node FORCE ROW LEVEL SECURITY;

-- Public law, readable by any authenticated session; still gated on having one.
CREATE POLICY reg_node_read ON reg_node
    FOR SELECT USING (current_user_id() IS NOT NULL);


CREATE TABLE reg_xref (
    from_id  text NOT NULL REFERENCES reg_node(node_id) ON DELETE CASCADE,
    kind     text NOT NULL CHECK (kind IN ('absolute', 'relative', 'statutory')),
    target   text NOT NULL,
    -- Statutory references point outside the CFR (e.g. 'FDCPA 806(5)') and have
    -- no row to resolve to, so this is nullable by design rather than by
    -- oversight.
    to_id    text REFERENCES reg_node(node_id) ON DELETE SET NULL,
    raw      text NOT NULL DEFAULT '',
    PRIMARY KEY (from_id, kind, target)
);

CREATE INDEX reg_xref_to_idx ON reg_xref (to_id);

ALTER TABLE reg_xref ENABLE ROW LEVEL SECURITY;
ALTER TABLE reg_xref FORCE ROW LEVEL SECURITY;

CREATE POLICY reg_xref_read ON reg_xref
    FOR SELECT USING (current_user_id() IS NOT NULL);


CREATE POLICY reg_node_privileged ON reg_node
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

CREATE POLICY reg_xref_privileged ON reg_xref
    FOR ALL USING (app_is_privileged())
    WITH CHECK (app_is_privileged());

COMMIT;
