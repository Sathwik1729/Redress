"""HTTP surface.

Every route that touches tenant data declares who may call it, as a dependency
on the handler. That is the structural fix for the predecessor's failure mode,
where page-level middleware guarded `/hr-admin` while `/api/hr-admin/*` sat
open: here a route cannot be written without answering the authorization
question, because the dependency is in the signature.

Handlers open a tenant-scoped cursor via db.session(...), so row-level security
applies to every statement. db.privileged() is not imported here and is not
reachable from any route.
"""

from __future__ import annotations

import secrets
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, Field

from . import auth, db

app = FastAPI(
    title="Redress",
    description="Regulation-grounded consumer complaint triage. "
                "Decision support, not legal advice.",
    version="1.0.0",
)

ANALYST = auth.require_role("analyst", "supervisor", "admin")
SUPERVISOR = auth.require_role("supervisor", "admin")


# ------------------------------------------------------------------ models

class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    token: str
    email: str
    org_id: str
    roles: list[str]


class ComplaintIn(BaseModel):
    narrative: str = Field(min_length=40, max_length=20000)
    product: str | None = None
    company: str | None = None


class ComplaintOut(BaseModel):
    id: str
    public_ref: str
    status: str
    product: str | None = None
    company: str | None = None
    created_at: str


# ------------------------------------------------------------------- infra

@app.get("/health")
def health() -> dict[str, str]:
    """Unauthenticated on purpose: a load balancer must reach it."""
    return {"status": "ok"}


@app.post("/auth/login", response_model=LoginResponse)
def login(body: LoginRequest) -> Any:
    token = auth.login(body.email, body.password)
    if token is None:
        # One message for both unknown-user and wrong-password, so the endpoint
        # cannot be used to enumerate accounts.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid credentials",
        )
    principal = auth.resolve(token)
    assert principal is not None
    return LoginResponse(
        token=token,
        email=principal.email,
        org_id=principal.org_id,
        roles=sorted(principal.roles),
    )


@app.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, _: auth.Principal = Depends(auth.current_principal)):
    header = request.headers.get("authorization", "")
    auth.logout(header.partition(" ")[2].strip())


@app.get("/me", response_model=LoginResponse)
def me(principal: auth.Principal = Depends(auth.current_principal)) -> Any:
    return LoginResponse(
        token="", email=principal.email, org_id=principal.org_id,
        roles=sorted(principal.roles),
    )


# -------------------------------------------------------------- complaints

def _public_ref(cursor: Any) -> str:
    """A collision-checked reference.

    The predecessor drew a 4-digit number from Math.random() -- 9,000 possible
    values -- and retried on conflict. This has ~10^11 and the unique index is
    the real guarantee; the loop only avoids surfacing an error on the rare
    collision.
    """
    for _ in range(5):
        candidate = f"RDX-{secrets.token_hex(4).upper()}"
        cursor.execute("SELECT 1 FROM complaint WHERE public_ref = %s", (candidate,))
        if cursor.fetchone() is None:
            return candidate
    raise HTTPException(status_code=500, detail="could not allocate a reference")


@app.post("/complaints", response_model=ComplaintOut, status_code=201)
def create_complaint(
    body: ComplaintIn,
    principal: auth.Principal = Depends(ANALYST),
) -> Any:
    with db.session(principal.user_id, principal.org_id) as cursor:
        reference = _public_ref(cursor)
        cursor.execute(
            """
            INSERT INTO complaint (org_id, public_ref, narrative, product, company)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, public_ref, status, product, company, created_at
            """,
            (principal.org_id, reference, body.narrative, body.product, body.company),
        )
        row = cursor.fetchone()
        db.record_audit(
            cursor, org_id=principal.org_id, actor_id=principal.user_id,
            action="create", entity="complaint", entity_id=str(row["id"]),
            after={"public_ref": reference},
        )
    return ComplaintOut(
        id=str(row["id"]), public_ref=row["public_ref"], status=row["status"],
        product=row["product"], company=row["company"],
        created_at=row["created_at"].isoformat(),
    )


@app.get("/complaints", response_model=list[ComplaintOut])
def list_complaints(
    principal: auth.Principal = Depends(ANALYST),
    limit: int = 50,
) -> Any:
    # No WHERE org_id here on purpose: RLS supplies it. If the policy were ever
    # dropped this query would start leaking, which is exactly what the
    # cross-tenant test exists to catch.
    with db.session(principal.user_id, principal.org_id) as cursor:
        cursor.execute(
            "SELECT id, public_ref, status, product, company, created_at"
            " FROM complaint ORDER BY created_at DESC LIMIT %s",
            (min(limit, 200),),
        )
        rows = cursor.fetchall()
    return [
        ComplaintOut(
            id=str(r["id"]), public_ref=r["public_ref"], status=r["status"],
            product=r["product"], company=r["company"],
            created_at=r["created_at"].isoformat(),
        )
        for r in rows
    ]


@app.get("/complaints/{complaint_id}", response_model=ComplaintOut)
def get_complaint(
    complaint_id: str,
    principal: auth.Principal = Depends(ANALYST),
) -> Any:
    with db.session(principal.user_id, principal.org_id) as cursor:
        cursor.execute(
            "SELECT id, public_ref, status, product, company, created_at"
            " FROM complaint WHERE id = %s",
            (complaint_id,),
        )
        row = cursor.fetchone()
    if row is None:
        # Another tenant's row is filtered out by RLS and reaches here as a
        # plain 404. Returning 403 would confirm the id exists.
        raise HTTPException(status_code=404, detail="not found")
    return ComplaintOut(
        id=str(row["id"]), public_ref=row["public_ref"], status=row["status"],
        product=row["product"], company=row["company"],
        created_at=row["created_at"].isoformat(),
    )


class StatusUpdate(BaseModel):
    status: str


@app.patch("/complaints/{complaint_id}/status", response_model=ComplaintOut)
def update_status(
    complaint_id: str,
    body: StatusUpdate,
    principal: auth.Principal = Depends(SUPERVISOR),
) -> Any:
    with db.session(principal.user_id, principal.org_id) as cursor:
        cursor.execute("SELECT status FROM complaint WHERE id = %s", (complaint_id,))
        existing = cursor.fetchone()
        if existing is None:
            raise HTTPException(status_code=404, detail="not found")

        cursor.execute(
            "UPDATE complaint SET status = %s WHERE id = %s"
            " RETURNING id, public_ref, status, product, company, created_at",
            (body.status, complaint_id),
        )
        row = cursor.fetchone()
        db.record_audit(
            cursor, org_id=principal.org_id, actor_id=principal.user_id,
            action="status_change", entity="complaint", entity_id=complaint_id,
            before={"status": existing["status"]}, after={"status": body.status},
        )
    return ComplaintOut(
        id=str(row["id"]), public_ref=row["public_ref"], status=row["status"],
        product=row["product"], company=row["company"],
        created_at=row["created_at"].isoformat(),
    )


# ------------------------------------------------------------- regulations

@app.get("/regulations/{node_id}")
def get_provision(
    node_id: str,
    principal: auth.Principal = Depends(auth.current_principal),
) -> Any:
    """Resolve a citation to its provision, with any official interpretation.

    This is the read side of the citation gate: a brief's citations are node
    ids, and this is how a reviewer checks one.
    """
    with db.session(principal.user_id, principal.org_id) as cursor:
        cursor.execute(
            "SELECT node_id, citation, heading, body, node_type, section_heading"
            " FROM reg_node WHERE node_id = %s",
            (node_id,),
        )
        node = cursor.fetchone()
        if node is None:
            raise HTTPException(status_code=404, detail="no such provision")
        cursor.execute(
            "SELECT node_id, citation, heading, body FROM reg_node"
            " WHERE interprets = %s ORDER BY comment_number",
            (node_id,),
        )
        commentary = cursor.fetchall()
    return {"provision": node, "official_interpretations": commentary}


@app.get("/audit")
def read_audit(
    principal: auth.Principal = Depends(SUPERVISOR),
    limit: int = 100,
) -> Any:
    with db.session(principal.user_id, principal.org_id) as cursor:
        cursor.execute(
            "SELECT action, entity, entity_id, before, after, at"
            " FROM audit_log ORDER BY at DESC LIMIT %s",
            (min(limit, 500),),
        )
        return cursor.fetchall()
