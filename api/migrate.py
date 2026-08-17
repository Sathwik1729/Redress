#!/usr/bin/env python3
"""Apply migrations, seed roles, and load the corpus.

    python -m api.migrate                    # apply pending migrations
    python -m api.migrate --seed             # + demo org, users, roles
    python -m api.migrate --load-corpus      # + 12 CFR from ingest/out

Migrations are applied in filename order and recorded, so re-running is a no-op.
Each file is a single transaction: a failure leaves nothing half-applied.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from api import auth, db  # noqa: E402

MIGRATIONS = Path(__file__).parent.parent / "migrations"
INGEST_OUT = Path(__file__).parent.parent / "ingest" / "out"
CORPUS_VERSION = "2026-08-01"


def apply_migrations() -> int:
    files = sorted(glob.glob(str(MIGRATIONS / "*.sql")))
    applied = 0

    with db.privileged("migrate") as cursor:
        cursor.execute("CREATE EXTENSION IF NOT EXISTS citext")
        cursor.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS schema_migration ("
            " filename text PRIMARY KEY,"
            " applied_at timestamptz NOT NULL DEFAULT now())"
        )
        cursor.execute("SELECT filename FROM schema_migration")
        done = {r["filename"] for r in cursor.fetchall()}

    for path in files:
        name = os.path.basename(path)
        if name in done:
            print(f"  = {name}")
            continue
        sql = Path(path).read_text()
        with db.privileged("migrate") as cursor:
            cursor.execute(sql)
            cursor.execute(
                "INSERT INTO schema_migration (filename) VALUES (%s)"
                " ON CONFLICT DO NOTHING",
                (name,),
            )
        print(f"  + {name}")
        applied += 1
    return applied


def seed() -> None:
    """Create a demo organisation and three role-holding users.

    Passwords come from the environment or are generated and printed once.
    There is deliberately no default password and no credential branch in the
    auth path -- these are ordinary rows, revocable like any other user.
    """
    accounts = [
        ("analyst@redress.local", "analyst"),
        ("supervisor@redress.local", "supervisor"),
        ("admin@redress.local", "admin"),
    ]

    with db.privileged("seed") as cursor:
        cursor.execute(
            "INSERT INTO organization (name, slug) VALUES (%s, %s)"
            " ON CONFLICT (slug) DO UPDATE SET name = EXCLUDED.name"
            " RETURNING id",
            ("Demo Bureau", "demo"),
        )
        org_id = cursor.fetchone()["id"]

        for email, role in accounts:
            env_key = f"REDRESS_SEED_{role.upper()}_PASSWORD"
            password = os.environ.get(env_key) or secrets.token_urlsafe(12)
            cursor.execute(
                "INSERT INTO app_user (org_id, email, password_hash)"
                " VALUES (%s, %s, %s)"
                " ON CONFLICT (email) DO UPDATE SET password_hash = EXCLUDED.password_hash"
                " RETURNING id",
                (org_id, email, auth.hash_password(password)),
            )
            user_id = cursor.fetchone()["id"]
            cursor.execute(
                "INSERT INTO user_role (user_id, role) VALUES (%s, %s)"
                " ON CONFLICT DO NOTHING",
                (user_id, role),
            )
            source = "from env" if os.environ.get(env_key) else "generated"
            print(f"  {email:<30} {role:<11} {password}   ({source})")

    print("\n  Store these now; only the Argon2 hash is kept.")


def load_corpus() -> None:
    """Load parsed nodes from ingest/out into reg_node.

    Two passes: every node first, then the interprets edges. A comment can
    reference a rule that has not been inserted yet, and the self-referencing
    foreign key would reject it on a single pass.
    """
    files = sorted(INGEST_OUT.glob("*-nodes.jsonl"))
    if not files:
        raise SystemExit(f"no parsed nodes in {INGEST_OUT}; run ingest/build.py first")

    seen: set[str] = set()
    ambiguous = 0
    nodes, edges, xrefs = [], [], []
    for path in files:
        for line in path.open():
            row = json.loads(line)
            # A duplicate node_id means two comment blocks anchored to the same
            # provision and both numbered from 1, so the id does not identify
            # one thing. Counted and skipped: a citation that cannot be resolved
            # unambiguously should not be citable.
            if row["node_id"] in seen:
                ambiguous += 1
                continue
            seen.add(row["node_id"])
            nodes.append((
                row["node_id"], row["part"], row.get("subpart"), row["section"],
                row.get("path", []), row["citation"], row.get("heading", ""),
                row.get("body", ""), row["node_type"], row.get("depth", 0),
                row.get("section_heading", ""), row.get("comment_number"),
                row.get("embed_text", ""), CORPUS_VERSION,
            ))
            if row.get("interprets"):
                edges.append((row["interprets"], row["node_id"]))
            for ref in row.get("xrefs", []):
                xrefs.append((row["node_id"], ref["kind"], ref["target"],
                              ref.get("raw", "")))

    import psycopg2.extras

    with db.privileged("load_corpus") as cursor:
        psycopg2.extras.execute_batch(
            cursor,
            """
            INSERT INTO reg_node (node_id, part, subpart, section, path, citation,
                                  heading, body, node_type, depth, section_heading,
                                  comment_number, embed_text, version_date)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (node_id) DO NOTHING
            """,
            nodes, page_size=500,
        )
        psycopg2.extras.execute_batch(
            cursor,
            "UPDATE reg_node SET interprets = %s WHERE node_id = %s",
            edges, page_size=500,
        )
        # to_id is resolved by join; statutory targets legitimately stay NULL.
        psycopg2.extras.execute_batch(
            cursor,
            """
            INSERT INTO reg_xref (from_id, kind, target, raw, to_id)
            VALUES (%s, %s, %s, %s,
                    (SELECT node_id FROM reg_node WHERE node_id = %s))
            ON CONFLICT DO NOTHING
            """,
            [(f, k, t, r, t) for f, k, t, r in xrefs], page_size=500,
        )
        cursor.execute("SELECT count(*) AS n FROM reg_node")
        total = cursor.fetchone()["n"]
        cursor.execute("SELECT count(*) AS n FROM reg_node WHERE interprets IS NOT NULL")
        bound = cursor.fetchone()["n"]
        cursor.execute("SELECT count(*) AS n FROM reg_xref WHERE to_id IS NOT NULL")
        resolved = cursor.fetchone()["n"]

    print(f"  reg_node          {total:,}")
    print(f"  ambiguous skipped {ambiguous:,}   duplicate comment ids, not citable")
    print(f"  interprets edges  {bound:,}")
    print(f"  resolved xrefs    {resolved:,}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="store_true")
    parser.add_argument("--load-corpus", action="store_true")
    args = parser.parse_args()

    print(f"\n  database: {db.DSN}\n")
    print("  migrations")
    count = apply_migrations()
    print(f"  {count} applied\n")

    if args.seed:
        print("  seed accounts")
        seed()
        print()
    if args.load_corpus:
        print("  corpus")
        load_corpus()
        print()

    db.close_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
