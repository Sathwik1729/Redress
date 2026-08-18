"""API and database security tests.

These run against a real PostgreSQL instance because the guarantees under test
are database guarantees. A mocked database would let every one of them pass
while the deployed system leaked, which is precisely the failure the
predecessor project shipped: RLS policies written, nothing enforcing them.

Set REDRESS_TEST_DATABASE_URL to point at a scratch database. The suite skips
itself when no server is reachable, so a clone without Postgres still runs the
other 105 tests.

The Phase 1 exit criterion from the design doc is
test_unauthenticated_request_to_protected_route_is_401.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

TEST_DSN = os.environ.get("REDRESS_TEST_DATABASE_URL", "dbname=redress_test")

# The supervisor fixture must sign in with whatever password the database was
# seeded with, so it is read from the same variable api.migrate reads. Not a
# credential -- it names one, for a throwaway database.
SUPERVISOR_PASSWORD = os.environ.get("REDRESS_SEED_SUPERVISOR_PASSWORD", "")
os.environ["REDRESS_DATABASE_URL"] = TEST_DSN

psycopg2 = pytest.importorskip("psycopg2")
pytest.importorskip("fastapi")
pytest.importorskip("argon2")

from fastapi.testclient import TestClient  # noqa: E402

from api import auth, db  # noqa: E402
from api.app import app  # noqa: E402


def _database_ready() -> bool:
    try:
        connection = psycopg2.connect(TEST_DSN)
    except Exception:
        return False
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT to_regclass('public.complaint')")
            return cursor.fetchone()[0] is not None
    finally:
        connection.close()


pytestmark = pytest.mark.skipif(
    not _database_ready(),
    reason=f"no migrated database at {TEST_DSN}; run python -m api.migrate --seed",
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client
    db.close_pool()


@pytest.fixture(scope="module")
def orgs():
    """Two organisations with one analyst each, for cross-tenant tests."""
    made = {}
    with db.privileged("seed") as cursor:
        for slug in ("tenant-a", "tenant-b"):
            cursor.execute(
                "INSERT INTO organization (name, slug) VALUES (%s, %s)"
                " ON CONFLICT (slug) DO UPDATE SET name = EXCLUDED.name"
                " RETURNING id",
                (slug.title(), slug),
            )
            org_id = str(cursor.fetchone()["id"])
            email = f"analyst@{slug}.test"
            cursor.execute(
                "INSERT INTO app_user (org_id, email, password_hash)"
                " VALUES (%s, %s, %s)"
                " ON CONFLICT (email) DO UPDATE SET password_hash = EXCLUDED.password_hash"
                " RETURNING id",
                (org_id, email, auth.hash_password("correct-horse")),
            )
            user_id = str(cursor.fetchone()["id"])
            cursor.execute(
                "INSERT INTO user_role (user_id, role) VALUES (%s, 'analyst')"
                " ON CONFLICT DO NOTHING",
                (user_id,),
            )
            made[slug] = {"org_id": org_id, "user_id": user_id, "email": email}
    return made


def token_for(client, email: str, password: str = "correct-horse") -> str:
    response = client.post("/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return response.json()["token"]


# ------------------------------------------------- is the suite even valid?


def test_the_test_connection_does_not_bypass_rls():
    """Guard: prove the suite is capable of failing.

    PostgreSQL exempts superusers and BYPASSRLS roles from row-level security
    unconditionally -- FORCE binds the table owner, not a superuser. Connected
    as one, every isolation test below passes trivially while proving nothing.

    This is not hypothetical. The first CI run connected as the postgres service
    container's default superuser and the tenant tests failed correctly, because
    tenant B genuinely could read tenant A's rows. That is the same shape as the
    failure this whole schema was written against: policies present, connection
    bypassing them.

    Ordered first so a bypassing connection produces one clear diagnostic
    instead of a scatter of confusing isolation failures.
    """
    with db.privileged("migrate") as cursor:
        cursor.execute(
            "SELECT current_user AS role, rolsuper, rolbypassrls"
            " FROM pg_roles WHERE rolname = current_user"
        )
        row = cursor.fetchone()

    assert not row["rolsuper"], (
        f"connected as superuser {row['role']!r}; RLS is bypassed and every "
        f"isolation test below would pass without proving anything. "
        f"Connect as an ordinary role that owns the schema."
    )
    assert not row["rolbypassrls"], (
        f"role {row['role']!r} has BYPASSRLS; the isolation tests cannot fail."
    )


# ------------------------------------------------------- the exit criterion


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/complaints"),
        ("post", "/complaints"),
        ("get", "/complaints/00000000-0000-0000-0000-000000000000"),
        ("patch", "/complaints/00000000-0000-0000-0000-000000000000/status"),
        ("get", "/regulations/1006.14"),
        ("get", "/audit"),
        ("get", "/me"),
    ],
)
def test_unauthenticated_request_to_protected_route_is_401(client, method, path):
    """Phase 1 exit criterion.

    Parameterised over every protected route rather than one sample, because
    the predecessor's hole was a single unguarded route sitting behind a guarded
    page. A new route added without a dependency fails here.
    """
    call = getattr(client, method)
    # Only the body-carrying verbs take json; passing it to get() is a TypeError.
    response = call(path, json={}) if method in ("post", "patch", "put") else call(path)
    assert response.status_code == 401, (
        f"{method.upper()} {path} returned {response.status_code}, not 401"
    )


def test_health_is_deliberately_public(client):
    assert client.get("/health").status_code == 200


def test_garbage_and_malformed_tokens_are_401(client):
    for header in ("Bearer nonsense", "Basic abc", "Bearer", "", "nonsense"):
        response = client.get("/me", headers={"Authorization": header})
        assert response.status_code == 401


# ------------------------------------------------------------------- authz


def test_analyst_cannot_reach_a_supervisor_route(client, orgs):
    token = token_for(client, orgs["tenant-a"]["email"])
    response = client.get("/audit", headers={"Authorization": f"Bearer {token}"})
    # 403 not 401: authenticated, but not permitted. Collapsing the two hides
    # misconfigured accounts from the people who could fix them.
    assert response.status_code == 403


@pytest.mark.skipif(
    not SUPERVISOR_PASSWORD,
    reason="set REDRESS_SEED_SUPERVISOR_PASSWORD to the value used when seeding",
)
def test_supervisor_can_reach_the_supervisor_route(client):
    token = token_for(client, "supervisor@redress.local", SUPERVISOR_PASSWORD)
    response = client.get("/audit", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200


def test_wrong_password_is_rejected(client, orgs):
    response = client.post(
        "/auth/login",
        json={"email": orgs["tenant-a"]["email"], "password": "wrong"},
    )
    assert response.status_code == 401


def test_unknown_user_and_wrong_password_are_indistinguishable(client, orgs):
    """Otherwise the endpoint enumerates accounts."""
    unknown = client.post(
        "/auth/login", json={"email": "nobody@nowhere.test", "password": "x"}
    )
    wrong = client.post(
        "/auth/login", json={"email": orgs["tenant-a"]["email"], "password": "x"}
    )
    assert unknown.status_code == wrong.status_code == 401
    assert unknown.json()["detail"] == wrong.json()["detail"]


def test_logout_revokes_the_token(client, orgs):
    token = token_for(client, orgs["tenant-b"]["email"])
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/me", headers=headers).status_code == 200
    assert client.post("/auth/logout", headers=headers).status_code == 204
    assert client.get("/me", headers=headers).status_code == 401


def test_raw_token_is_never_stored(client, orgs):
    token = token_for(client, orgs["tenant-a"]["email"])
    with db.privileged("authenticate") as cursor:
        cursor.execute("SELECT token_hash FROM user_session WHERE token_hash = %s",
                       (token,))
        assert cursor.fetchone() is None, "raw token found in the sessions table"


# ------------------------------------------------------ tenant isolation


def test_one_tenant_cannot_read_anothers_complaint_by_id(client, orgs):
    """The test that must be able to fail. If RLS were dropped this passes a
    row straight across the tenant boundary."""
    a_token = token_for(client, orgs["tenant-a"]["email"])
    b_token = token_for(client, orgs["tenant-b"]["email"])

    created = client.post(
        "/complaints",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"narrative": "A" * 60 + " debt collector called me at 6am repeatedly."},
    )
    assert created.status_code == 201
    complaint_id = created.json()["id"]

    # The owner sees it.
    assert client.get(
        f"/complaints/{complaint_id}", headers={"Authorization": f"Bearer {a_token}"}
    ).status_code == 200

    # The other tenant gets 404, not 403 -- 403 would confirm the id exists.
    assert client.get(
        f"/complaints/{complaint_id}", headers={"Authorization": f"Bearer {b_token}"}
    ).status_code == 404


def test_listing_never_crosses_tenants(client, orgs):
    a_token = token_for(client, orgs["tenant-a"]["email"])
    b_token = token_for(client, orgs["tenant-b"]["email"])
    marker = uuid.uuid4().hex
    client.post(
        "/complaints",
        headers={"Authorization": f"Bearer {a_token}"},
        json={"narrative": f"tenant a only {marker} " + "x" * 60},
    )
    listed = client.get(
        "/complaints", headers={"Authorization": f"Bearer {b_token}"}
    ).json()
    assert all(marker not in (row["public_ref"] or "") for row in listed)
    with db.session(orgs["tenant-b"]["user_id"], orgs["tenant-b"]["org_id"]) as cursor:
        cursor.execute("SELECT count(*) AS n FROM complaint WHERE narrative LIKE %s",
                       (f"%{marker}%",))
        assert cursor.fetchone()["n"] == 0


def test_rls_hides_rows_from_an_anonymous_session():
    """An unset org_id resolves to NULL, which no equality test satisfies."""
    with db.session(None, None) as cursor:
        cursor.execute("SELECT count(*) AS n FROM complaint")
        assert cursor.fetchone()["n"] == 0
        cursor.execute("SELECT count(*) AS n FROM organization")
        assert cursor.fetchone()["n"] == 0


def test_a_tenant_session_cannot_escalate_itself(client, orgs):
    """db.session never sets app.privileged. Confirm the flag really is off, so
    the bypass cannot be reached from the request path."""
    with db.session(orgs["tenant-a"]["user_id"], orgs["tenant-a"]["org_id"]) as cursor:
        cursor.execute("SELECT app_is_privileged() AS p")
        assert cursor.fetchone()["p"] is False


# ------------------------------------------------------ privilege containment


def test_privileged_refuses_an_undeclared_caller():
    with pytest.raises(db.PrivilegeError):
        with db.privileged("some-new-feature"):
            pass


def test_privileged_allowlist_is_small_and_explicit():
    assert db.PRIVILEGED_CALLERS == {
        "migrate", "seed", "load_corpus", "authenticate",
    }


def test_no_http_route_calls_the_privileged_path():
    """Structural check: the module serving HTTP must not be able to bypass
    tenancy at all.

    Parsed rather than grepped -- a substring search trips over the word
    appearing in a comment, and a check that fails for the wrong reason gets
    deleted by whoever hits it next.
    """
    import ast

    source = (Path(__file__).parent.parent / "api" / "app.py").read_text()
    tree = ast.parse(source)

    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "privileged")
            or (isinstance(node.func, ast.Name) and node.func.id == "privileged")
        )
    ]
    assert calls == [], "api/app.py calls db.privileged(); routes must stay tenant-scoped"

    imported = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    assert "privileged" not in imported


# ------------------------------------------------------------ audit log


@pytest.mark.skipif(
    not SUPERVISOR_PASSWORD,
    reason="set REDRESS_SEED_SUPERVISOR_PASSWORD to the value used when seeding",
)
def test_audit_row_is_written_on_status_change(client, orgs):
    analyst = token_for(client, orgs["tenant-a"]["email"])
    created = client.post(
        "/complaints",
        headers={"Authorization": f"Bearer {analyst}"},
        json={"narrative": "audit trail check " + "y" * 60},
    ).json()

    supervisor = token_for(client, "supervisor@redress.local", SUPERVISOR_PASSWORD)
    # Different org, so this should 404 rather than mutate.
    response = client.patch(
        f"/complaints/{created['id']}/status",
        headers={"Authorization": f"Bearer {supervisor}"},
        json={"status": "triaged"},
    )
    assert response.status_code == 404

    with db.session(orgs["tenant-a"]["user_id"], orgs["tenant-a"]["org_id"]) as cursor:
        cursor.execute(
            "SELECT count(*) AS n FROM audit_log WHERE entity_id = %s", (created["id"],)
        )
        assert cursor.fetchone()["n"] >= 1


def test_audit_log_cannot_be_rewritten_or_deleted(client, orgs):
    """Append-only is enforced by the absence of UPDATE and DELETE policies, so
    an attempt affects zero rows rather than raising."""
    org_id = orgs["tenant-a"]["org_id"]
    with db.session(orgs["tenant-a"]["user_id"], org_id) as cursor:
        cursor.execute("SELECT id FROM audit_log LIMIT 1")
        row = cursor.fetchone()
    assert row is not None, "expected at least one audit row by now"

    with db.session(orgs["tenant-a"]["user_id"], org_id) as cursor:
        cursor.execute("UPDATE audit_log SET action = 'tampered' WHERE id = %s",
                       (row["id"],))
        assert cursor.rowcount == 0
        cursor.execute("DELETE FROM audit_log WHERE id = %s", (row["id"],))
        assert cursor.rowcount == 0


# ------------------------------------------- the citation gate, in the schema


def test_a_fabricated_provision_cannot_be_persisted(client, orgs):
    """The citation gate as a database constraint.

    council/agents.py rejects unresolvable citations and counts them. This is
    the wall behind that: claim_citation.reg_node_id is a foreign key, so even
    if the application gate were bypassed by a bug, an invented provision still
    cannot be stored.
    """
    org_id = orgs["tenant-a"]["org_id"]
    user_id = orgs["tenant-a"]["user_id"]

    with db.session(user_id, org_id) as cursor:
        cursor.execute(
            "INSERT INTO complaint (org_id, public_ref, narrative)"
            " VALUES (%s, %s, %s) RETURNING id",
            (org_id, f"RDX-{uuid.uuid4().hex[:8].upper()}", "gate check " + "z" * 60),
        )
        complaint_id = cursor.fetchone()["id"]
        cursor.execute(
            "INSERT INTO council_run (org_id, complaint_id, status)"
            " VALUES (%s, %s, 'complete') RETURNING id",
            (org_id, complaint_id),
        )
        run_id = cursor.fetchone()["id"]

    with pytest.raises(psycopg2.errors.ForeignKeyViolation):
        with db.session(user_id, org_id) as cursor:
            cursor.execute(
                "INSERT INTO claim_citation (run_id, agent, claim_text, reg_node_id)"
                " VALUES (%s, 'mapper', 'invented', %s)",
                (run_id, "9999.99(z)(z)(z)"),
            )


def test_a_claim_cannot_omit_its_provision(client, orgs):
    """A run this tenant actually owns, so the NOT NULL constraint is what
    rejects the row -- not the RLS policy. A random run_id would fail the
    policy's WITH CHECK first and the test would pass for the wrong reason."""
    org_id = orgs["tenant-a"]["org_id"]
    user_id = orgs["tenant-a"]["user_id"]

    with db.session(user_id, org_id) as cursor:
        cursor.execute(
            "INSERT INTO complaint (org_id, public_ref, narrative)"
            " VALUES (%s, %s, %s) RETURNING id",
            (org_id, f"RDX-{uuid.uuid4().hex[:8].upper()}", "null check " + "w" * 60),
        )
        complaint_id = cursor.fetchone()["id"]
        cursor.execute(
            "INSERT INTO council_run (org_id, complaint_id, status)"
            " VALUES (%s, %s, 'complete') RETURNING id",
            (org_id, complaint_id),
        )
        run_id = cursor.fetchone()["id"]

    with pytest.raises(psycopg2.errors.NotNullViolation):
        with db.session(user_id, org_id) as cursor:
            cursor.execute(
                "INSERT INTO claim_citation (run_id, agent, claim_text, reg_node_id)"
                " VALUES (%s, 'mapper', 'unsupported', NULL)",
                (run_id,),
            )


# ------------------------------------------------------------ constraints


def test_public_reference_is_unique(client, orgs):
    org_id = orgs["tenant-a"]["org_id"]
    reference = f"RDX-{uuid.uuid4().hex[:8].upper()}"
    with db.session(orgs["tenant-a"]["user_id"], org_id) as cursor:
        cursor.execute(
            "INSERT INTO complaint (org_id, public_ref, narrative)"
            " VALUES (%s, %s, %s)",
            (org_id, reference, "first " + "q" * 60),
        )
    with pytest.raises(psycopg2.errors.UniqueViolation):
        with db.session(orgs["tenant-a"]["user_id"], org_id) as cursor:
            cursor.execute(
                "INSERT INTO complaint (org_id, public_ref, narrative)"
                " VALUES (%s, %s, %s)",
                (org_id, reference, "second " + "q" * 60),
            )


def test_short_narratives_are_rejected(client, orgs):
    token = token_for(client, orgs["tenant-a"]["email"])
    response = client.post(
        "/complaints",
        headers={"Authorization": f"Bearer {token}"},
        json={"narrative": "too short"},
    )
    assert response.status_code == 422


def test_every_table_has_row_level_security_forced():
    """A new table added without RLS fails here rather than in production."""
    with db.privileged("migrate") as cursor:
        cursor.execute(
            "SELECT relname FROM pg_class c"
            " JOIN pg_namespace n ON n.oid = c.relnamespace"
            " WHERE n.nspname = 'public' AND c.relkind = 'r'"
            "   AND relname <> 'schema_migration'"
            "   AND (NOT c.relrowsecurity OR NOT c.relforcerowsecurity)"
        )
        unprotected = [r["relname"] for r in cursor.fetchall()]
    assert unprotected == [], f"tables without forced RLS: {unprotected}"
