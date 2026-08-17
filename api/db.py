"""Database access, and the containment of privilege.

The predecessor project's defining security failure was that every query ran
through a service-role client, which bypasses row-level security entirely. RLS
policies existed; nothing enforced them. The fix is not to write better policies
but to make the privileged path hard to reach and obvious when used.

Two ways in, and only two:

  session(user_id, org_id)   the default. Sets app.user_id and app.org_id for
                             the transaction, so every RLS policy applies. This
                             is what request handlers get.

  privileged(reason)         bypasses tenant scoping. Refuses to run unless the
                             caller names itself in PRIVILEGED_CALLERS, logs
                             every use, and is unreachable from any HTTP route.
                             Ingestion and migrations only.

Settings are applied with SET LOCAL, so they are scoped to the transaction and
cannot leak to the next borrower of a pooled connection.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

logger = logging.getLogger("redress.db")

DSN = os.environ.get("REDRESS_DATABASE_URL", "dbname=redress")

# The only call sites permitted to bypass tenant scoping. Adding to this list
# should require the same scrutiny as adding a new authentication path.
PRIVILEGED_CALLERS = frozenset({
    "migrate",           # schema application
    "seed",              # first-run bootstrap
    "load_corpus",       # ingesting 12 CFR, which is global and tenant-free
    "authenticate",      # session lookup happens before a user context exists
})

_pool: ThreadedConnectionPool | None = None


def pool() -> ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = ThreadedConnectionPool(1, 10, dsn=DSN)
    return _pool


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.closeall()
        _pool = None


class PrivilegeError(RuntimeError):
    """Raised when the privileged path is entered without a declared reason."""


@contextmanager
def _connection() -> Iterator[Any]:
    connection = pool().getconn()
    try:
        yield connection
    finally:
        pool().putconn(connection)


@contextmanager
def session(user_id: str | None, org_id: str | None) -> Iterator[Any]:
    """A tenant-scoped cursor. Every RLS policy applies inside it.

    Passing None for both yields an anonymous connection, which by design can
    read almost nothing: policies compare against current_org_id(), and an unset
    setting resolves to NULL, which no equality test satisfies.
    """
    with _connection() as connection:
        try:
            with connection.cursor(
                cursor_factory=psycopg2.extras.RealDictCursor
            ) as cursor:
                # SET LOCAL is transaction-scoped, so a pooled connection cannot
                # carry one request's identity into the next.
                cursor.execute(
                    "SELECT set_config('app.user_id', %s, true),"
                    "       set_config('app.org_id',  %s, true)",
                    (str(user_id or ""), str(org_id or "")),
                )
                yield cursor
            connection.commit()
        except Exception:
            connection.rollback()
            raise


@contextmanager
def privileged(reason: str) -> Iterator[Any]:
    """Bypass tenant scoping. Not reachable from any HTTP handler.

    The reason is checked against an allowlist rather than merely logged,
    because a log line does not stop anybody. Every use is recorded so the
    privileged surface can be audited by grepping one file.
    """
    if reason not in PRIVILEGED_CALLERS:
        raise PrivilegeError(
            f"privileged() refused for {reason!r}; "
            f"permitted callers are {sorted(PRIVILEGED_CALLERS)}"
        )
    logger.info("privileged database access: %s", reason)

    with _connection() as connection:
        try:
            with connection.cursor(
                cursor_factory=psycopg2.extras.RealDictCursor
            ) as cursor:
                # Every table carries exactly one FOR ALL policy keyed on this
                # setting (audit_log gets SELECT and INSERT only), so the bypass
                # surface is one grep. SET LOCAL keeps it inside the
                # transaction; a pooled connection cannot carry it onward.
                cursor.execute("SELECT set_config('app.privileged', 'on', true)")
                yield cursor
            connection.commit()
        except Exception:
            connection.rollback()
            raise


def record_audit(
    cursor: Any,
    *,
    org_id: str,
    actor_id: str | None,
    action: str,
    entity: str,
    entity_id: str | None = None,
    before: dict | None = None,
    after: dict | None = None,
) -> None:
    """Append to the audit log. There is no update or delete counterpart."""
    cursor.execute(
        """
        INSERT INTO audit_log (org_id, actor_id, action, entity, entity_id,
                               before, after)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            org_id,
            actor_id,
            action,
            entity,
            entity_id,
            psycopg2.extras.Json(before) if before is not None else None,
            psycopg2.extras.Json(after) if after is not None else None,
        ),
    )
