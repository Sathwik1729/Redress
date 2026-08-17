"""Authentication and authorization.

Two rules, both learned from the predecessor project:

1. **No credential branch anywhere.** JUSTra shipped a hardcoded
   `hr@justra.local` / `hr123` check that set a cookie the middleware accepted
   as full HR access. There is no equivalent here, not even behind an
   environment check -- demo accounts are seeded rows with real Argon2 hashes
   and can be rotated or deleted like any other user.

2. **Authorization at the data boundary, not the page boundary.** JUSTra guarded
   `/hr-admin` pages with middleware while leaving `/api/hr-admin/*` completely
   open, so every protected page's data was one curl away. Here `require_role`
   is a dependency on the route handler itself, so a route cannot be added
   without deciding who may call it.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError
from fastapi import Depends, HTTPException, Request, status

from . import db

_hasher = PasswordHasher()

SESSION_TTL = timedelta(hours=int(os.environ.get("REDRESS_SESSION_HOURS", "12")))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        _hasher.verify(password_hash, password)
        return True
    except (VerifyMismatchError, VerificationError):
        return False


def _token_hash(token: str) -> str:
    """Only the digest is stored, so a database dump yields no live sessions."""
    return hashlib.sha256(token.encode()).hexdigest()


@dataclass(frozen=True)
class Principal:
    user_id: str
    org_id: str
    email: str
    roles: frozenset[str]

    def has(self, *roles: str) -> bool:
        return bool(self.roles.intersection(roles))


def login(email: str, password: str) -> str | None:
    """Return a bearer token, or None. Timing is kept flat between the
    unknown-user and wrong-password cases so the endpoint cannot be used to
    enumerate accounts."""
    with db.privileged("authenticate") as cursor:
        cursor.execute(
            "SELECT id, org_id, password_hash, is_active FROM app_user"
            " WHERE email = %s",
            (email,),
        )
        row = cursor.fetchone()

    if row is None:
        # Burn a comparable amount of time on a throwaway hash.
        _hasher.hash("no-such-user")
        return None
    if not row["is_active"] or not verify_password(row["password_hash"], password):
        return None

    token = secrets.token_urlsafe(32)
    expires = datetime.now(timezone.utc) + SESSION_TTL
    with db.privileged("authenticate") as cursor:
        cursor.execute(
            "INSERT INTO user_session (token_hash, user_id, expires_at)"
            " VALUES (%s, %s, %s)",
            (_token_hash(token), row["id"], expires),
        )
    return token


def logout(token: str) -> None:
    with db.privileged("authenticate") as cursor:
        cursor.execute(
            "UPDATE user_session SET revoked_at = now() WHERE token_hash = %s",
            (_token_hash(token),),
        )


def resolve(token: str) -> Principal | None:
    with db.privileged("authenticate") as cursor:
        cursor.execute(
            """
            SELECT u.id, u.org_id, u.email,
                   coalesce(array_agg(r.role) FILTER (WHERE r.role IS NOT NULL),
                            '{}') AS roles
            FROM user_session s
            JOIN app_user u ON u.id = s.user_id
            LEFT JOIN user_role r ON r.user_id = u.id
            WHERE s.token_hash = %s
              AND s.revoked_at IS NULL
              AND s.expires_at > now()
              AND u.is_active
            GROUP BY u.id, u.org_id, u.email
            """,
            (_token_hash(token),),
        )
        row = cursor.fetchone()

    if row is None:
        return None
    return Principal(
        user_id=str(row["id"]),
        org_id=str(row["org_id"]),
        email=row["email"],
        roles=frozenset(row["roles"]),
    )


def _bearer(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" and token.strip() else None


async def current_principal(request: Request) -> Principal:
    """FastAPI dependency: 401 for a missing or invalid token."""
    token = _bearer(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = resolve(token)
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def require_role(*roles: str):
    """Dependency factory. Attach to any route that touches tenant data.

    Distinguishes 401 from 403 deliberately: unauthenticated means "who are
    you", forbidden means "you, specifically, may not". Collapsing them hides
    misconfigured accounts from the people who could fix them.
    """
    async def dependency(
        principal: Principal = Depends(current_principal),
    ) -> Principal:
        if roles and not principal.has(*roles):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"requires one of: {', '.join(sorted(roles))}",
            )
        return principal

    return dependency
