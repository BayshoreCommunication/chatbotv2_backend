"""
utils/session_guard.py
──────────────────────
One place that decides whether a still-unexpired dashboard JWT should keep
working. Every router decodes tokens on its own and only checks the
signature, so without this a token outlives the access it was issued for:

  - Owner tokens (no `team_member` claim) carry the owner's email. If the
    company's login email has changed since — most importantly when an admin
    took over ownership — the old owner's token is no longer valid.
  - Team-member tokens carry their `team_access_id`. Once that member is
    blocked or removed, their token stops working on the next request
    (instead of lasting until it expires).

Tokens that don't belong to a company account (e.g. the super-admin panel)
are left alone — the routers handle those.
"""

from __future__ import annotations

from typing import Any

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase


async def session_revoked(db: AsyncIOMotorDatabase, claims: dict[str, Any]) -> bool:
    sub = claims.get("sub")
    if not isinstance(sub, str) or not ObjectId.is_valid(sub):
        return False

    if claims.get("team_member"):
        team_id = claims.get("team_access_id")
        if not team_id or not ObjectId.is_valid(str(team_id)):
            return True
        member = await db["team_access"].find_one(
            {"_id": ObjectId(str(team_id)), "owner_id": ObjectId(sub), "status": "active"},
            {"_id": 1},
        )
        return member is None

    token_email = claims.get("email")
    if not isinstance(token_email, str) or not token_email:
        return False
    user = await db["users"].find_one({"_id": ObjectId(sub)}, {"email": 1})
    if user is None:
        return False  # not a company account token — let the router decide
    return (user.get("email") or "").strip().lower() != token_email.strip().lower()
