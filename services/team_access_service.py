from __future__ import annotations

import logging
import random
import re
import secrets
import string
from datetime import datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from config import settings
from utils.email import (
    send_new_owner_email,
    send_ownership_transferred_email,
    send_team_access_email,
    send_team_access_otp_email,
)

logger = logging.getLogger(__name__)

MAX_MEMBERS = 5
OTP_EXPIRE_MINUTES = 10
INVITE_EXPIRE_DAYS = 7


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _serialize(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id":         str(doc["_id"]),
        "owner_id":   str(doc["owner_id"]),
        "name":       doc.get("name", ""),
        "email":      doc.get("email", ""),
        "status":     doc.get("status", "pending"),
        "role":       doc.get("role", "member"),
        "created_at": doc.get("created_at", _now()),
        "updated_at": doc.get("updated_at", _now()),
    }


# ── Owner: add a team member ──────────────────────────────────────────────────

async def add_team_member(
    db: AsyncIOMotorDatabase,
    owner_id: ObjectId,
    name: str | None,
    email: str,
    role: str = "member",
) -> dict:
    email = email.strip().lower()
    name  = (name or "").strip() or email.split("@", 1)[0]

    # Enforce member limit (exclude revoked)
    active_count = await db["team_access"].count_documents(
        {"owner_id": owner_id, "status": {"$ne": "revoked"}}
    )
    if active_count >= MAX_MEMBERS:
        return {"error": "limit_reached", "detail": f"Maximum of {MAX_MEMBERS} team members reached."}

    # Block adding an email that belongs to a registered main user
    main_user = await db["users"].find_one(
        {"email": {"$regex": f"^{re.escape(email)}$", "$options": "i"}}, {"_id": 1},
    )
    if main_user:
        return {"error": "is_registered_user", "detail": "This email belongs to a registered account and cannot be added as a team member."}

    # No duplicate active/pending invite to same email under this owner
    # An email can belong to one team only: sign-in has to know which
    # account to open, so the same address on two teams would be ambiguous.
    elsewhere = await db["team_access"].find_one(
        {"owner_id": {"$ne": owner_id}, "email": email, "status": {"$nin": ["revoked"]}}, {"_id": 1},
    )
    if elsewhere:
        return {"error": "already_exists", "detail": "This email is already a team member of another account."}

    existing = await db["team_access"].find_one(
        {"owner_id": owner_id, "email": email, "status": {"$nin": ["revoked"]}}
    )
    if existing:
        status = existing.get("status", "pending")
        if status == "active":
            return {"error": "already_active", "detail": "This member already has active access."}
        if status == "pending" and _invite_expired(existing):
            # The old link has run out — adding them again sends a fresh one.
            token = secrets.token_urlsafe(32)
            now   = _now()
            updates = {
                "verify_token":      token,
                "verify_expires_at": now + timedelta(days=INVITE_EXPIRE_DAYS),
                "role":              role,
                "updated_at":        now,
            }
            await db["team_access"].update_one({"_id": existing["_id"]}, {"$set": updates})
            existing.update(updates)
            await _send_invite_email(db, owner_id, email, existing.get("name") or name, token)
            return {"ok": True, "member": _serialize(existing)}
        return {"error": "already_exists", "detail": "A pending invite already exists for this email."}

    token = secrets.token_urlsafe(32)
    now   = _now()
    doc   = {
        "owner_id":     owner_id,
        "name":         name,
        "email":        email,
        "status":       "pending",
        "role":         role,
        "verify_token": token,
        "verify_expires_at": now + timedelta(days=INVITE_EXPIRE_DAYS),
        "otp_code":     None,
        "otp_expires_at": None,
        "created_at":   now,
        "updated_at":   now,
    }
    result = await db["team_access"].insert_one(doc)
    doc["_id"] = result.inserted_id

    await _send_invite_email(db, owner_id, email, name, token)
    return {"ok": True, "member": _serialize(doc)}


def _invite_expired(member: dict[str, Any]) -> bool:
    """A pending invite's link lasts INVITE_EXPIRE_DAYS. Invites made before
    the expiry was stored count from when they were created."""
    expires = member.get("verify_expires_at")
    if expires is None and member.get("created_at"):
        expires = member["created_at"] + timedelta(days=INVITE_EXPIRE_DAYS)
    if expires is None:
        return False
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    return _now() > expires


async def _send_invite_email(
    db: AsyncIOMotorDatabase, owner_id: ObjectId, email: str, name: str, token: str,
) -> None:
    owner = await db["users"].find_one({"_id": owner_id}, {"company_name": 1})
    owner_name  = (owner or {}).get("company_name", "Your team")
    verify_link = f"{settings.FRONTEND_URL}/verify-team-access?token={token}"
    try:
        await send_team_access_email(
            to_email=email,
            member_name=name,
            owner_name=owner_name,
            verify_link=verify_link,
        )
    except Exception as exc:
        logger.warning("team_access.add.email_failed email=%s error=%s", email, exc)


# ── Public: verify token from email link ──────────────────────────────────────

async def verify_team_member(db: AsyncIOMotorDatabase, token: str) -> dict:
    member = await db["team_access"].find_one({"verify_token": token})
    if not member:
        return {"error": "invalid_token", "detail": "Invalid or expired verification link."}
    if member["status"] == "revoked":
        return {"error": "revoked", "detail": "This access has been revoked."}
    if member["status"] == "inactive":
        return {"error": "inactive", "detail": "Your access is currently disabled by the account owner."}
    if member["status"] == "active":
        return {"ok": True, "already_verified": True, "email": member["email"]}
    if _invite_expired(member):
        return {"error": "link_expired", "detail": "This invite link has expired. Ask the account owner or an admin to add you again."}

    # The token is kept (not cleared) so opening the link twice — a refresh,
    # a mail scanner, dev double-render — still says "active" instead of
    # "invalid link". Re-activation of a blocked member is prevented by the
    # status checks above.
    await db["team_access"].update_one(
        {"_id": member["_id"]},
        {"$set": {"status": "active", "updated_at": _now()}},
    )
    return {"ok": True, "already_verified": False, "email": member["email"]}


# ── Owner: list team members ──────────────────────────────────────────────────

async def list_team_members(db: AsyncIOMotorDatabase, owner_id: ObjectId) -> list[dict]:
    # Oldest first: the first admin in this list is the one who becomes the
    # owner if the owner is removed (see remove_owner).
    cursor  = db["team_access"].find({"owner_id": owner_id}).sort([("created_at", 1), ("_id", 1)])
    members = [_serialize(m) async for m in cursor]
    return members


# ── Owner: toggle active ↔ inactive (block/unblock) ──────────────────────────

async def toggle_member_status(
    db: AsyncIOMotorDatabase,
    owner_id: ObjectId,
    member_id: str,
    new_status: str,
) -> dict:
    if not ObjectId.is_valid(member_id):
        return {"error": "not_found", "detail": "Member not found."}

    result = await db["team_access"].update_one(
        {"_id": ObjectId(member_id), "owner_id": owner_id, "status": {"$nin": ["revoked"]}},
        {"$set": {"status": new_status, "updated_at": _now()}},
    )
    if result.matched_count == 0:
        return {"error": "not_found", "detail": "Member not found or already revoked."}
    return {"ok": True}


# ── Owner/admin: change a member's role ──────────────────────────────────────

async def change_member_role(
    db: AsyncIOMotorDatabase,
    owner_id: ObjectId,
    member_id: str,
    role: str,
) -> dict:
    if not ObjectId.is_valid(member_id):
        return {"error": "not_found", "detail": "Member not found."}

    result = await db["team_access"].update_one(
        {"_id": ObjectId(member_id), "owner_id": owner_id, "status": {"$ne": "revoked"}},
        {"$set": {"role": role, "updated_at": _now()}},
    )
    if result.matched_count == 0:
        return {"error": "not_found", "detail": "Member not found or already revoked."}
    return {"ok": True}


# ── Role lookup for authorization ─────────────────────────────────────────────

async def get_active_team_role(db: AsyncIOMotorDatabase, team_access_id: Any) -> str | None:
    """The live role of an ACTIVE team member, or None if blocked/revoked/unknown.

    Always read from the database rather than the JWT, so promoting, demoting,
    blocking or removing someone takes effect on their very next request."""
    if not team_access_id or not ObjectId.is_valid(str(team_access_id)):
        return None
    member = await db["team_access"].find_one(
        {"_id": ObjectId(str(team_access_id)), "status": "active"}, {"role": 1},
    )
    if not member:
        return None
    return member.get("role") or "member"


# ── Owner summary (shown at the top of the team list) ────────────────────────

async def get_owner_summary(db: AsyncIOMotorDatabase, owner_id: ObjectId) -> dict:
    owner = await db["users"].find_one({"_id": owner_id}, {"email": 1, "company_name": 1})
    if not owner:
        return {"error": "not_found", "detail": "Owner not found."}
    return {"email": owner.get("email", ""), "company_name": owner.get("company_name", "")}


# ── Admin: remove the owner — the first admin in the list takes over ────────

async def remove_owner(
    db: AsyncIOMotorDatabase,
    owner_id: ObjectId,
    acting_member_id: str,
) -> dict:
    """Any active admin can remove the account owner (the owner counts as an
    admin too). The new owner is the FIRST admin in the team list — the
    longest-standing active admin — which is the acting admin themselves when
    they're the only one.

    The company's id (the owner's users _id) never changes — every chat, lead,
    subscription and setting stays attached to it. Only the login identity on
    that users document is swapped to the successor's email:
      - the old owner's password is replaced with a random one, and every
        token they hold stops working (utils/session_guard.py compares the
        token's email with this document's),
      - the successor's team_access record is removed — they're the owner now
        and sign in with their own email (an emailed code; they can set a
        password with "forgot password"),
      - Stripe's customer email follows, so invoices go to the new owner,
      - the old owner (and the successor, if someone else acted) is emailed.
    """
    if not ObjectId.is_valid(acting_member_id):
        return {"error": "forbidden", "detail": "Only an admin can remove the owner."}

    actor = await db["team_access"].find_one({
        "_id": ObjectId(acting_member_id), "owner_id": owner_id,
        "status": "active", "role": "admin",
    })
    if not actor:
        return {"error": "forbidden", "detail": "Only an active admin can remove the owner."}

    successor = await db["team_access"].find_one(
        {"owner_id": owner_id, "status": "active", "role": "admin"},
        sort=[("created_at", 1), ("_id", 1)],
    )
    if not successor:  # can't happen — the actor is one — but never leave it ownerless
        return {"error": "forbidden", "detail": "No admin is available to become the owner."}

    owner = await db["users"].find_one({"_id": owner_id})
    if not owner:
        return {"error": "not_found", "detail": "Owner not found."}

    new_email = successor["email"].strip().lower()
    clash = await db["users"].find_one(
        {"email": {"$regex": f"^{re.escape(new_email)}$", "$options": "i"}, "_id": {"$ne": owner_id}},
        {"_id": 1},
    )
    if clash:
        return {"error": "email_in_use", "detail": f"{new_email} already belongs to another account, so it can't become the owner."}

    # Local import: services.user_service pulls in more than this module needs at import time.
    from services.user_service import hash_password

    company_name = (owner.get("company_name") or "").strip()
    old_email = owner.get("email", "")
    now = _now()
    await db["users"].update_one(
        {"_id": owner_id},
        {"$set": {
            "email":                    new_email,
            "hashed_password":          hash_password(secrets.token_urlsafe(32)),
            "is_verified":              True,
            "otp_code":                 None,
            "otp_expires_at":           None,
            "otp_attempts":             0,
            "previous_owner_email":     old_email,
            "ownership_transferred_at": now,
            "updated_at":               now,
        }},
    )
    await db["team_access"].delete_one({"_id": successor["_id"]})

    sub = await db["subscriptions"].find_one({"company_id": str(owner_id)}, {"stripe_customer_id": 1})
    customer_id = (sub or {}).get("stripe_customer_id")
    if customer_id:
        try:
            import stripe
            stripe.api_key = settings.STRIPE_SECRET_KEY
            stripe.Customer.modify(customer_id, email=new_email)
        except Exception as exc:
            logger.warning("team_access.remove_owner.stripe_email_failed customer=%s error=%s", customer_id, exc)

    try:
        await send_ownership_transferred_email(
            to_email=old_email,
            company_name=company_name or "your company",
            new_owner_name=successor.get("name", new_email),
            new_owner_email=new_email,
        )
    except Exception as exc:
        logger.warning("team_access.remove_owner.notify_failed error=%s", exc)

    successor_is_actor = successor["_id"] == actor["_id"]
    if not successor_is_actor:
        try:
            await send_new_owner_email(
                to_email=new_email,
                member_name=successor.get("name", new_email),
                company_name=company_name or "your company",
            )
        except Exception as exc:
            logger.warning("team_access.remove_owner.new_owner_notify_failed error=%s", exc)

    logger.info("team_access.owner_removed company_id=%s", owner_id)
    return {"ok": True, "new_owner_email": new_email, "you_are_new_owner": successor_is_actor}


# ── Owner: revoke access ──────────────────────────────────────────────────────

async def revoke_member(
    db: AsyncIOMotorDatabase,
    owner_id: ObjectId,
    member_id: str,
) -> dict:
    if not ObjectId.is_valid(member_id):
        return {"error": "not_found", "detail": "Member not found."}

    result = await db["team_access"].update_one(
        {"_id": ObjectId(member_id), "owner_id": owner_id},
        {"$set": {"status": "revoked", "otp_code": None, "updated_at": _now()}},
    )
    if result.matched_count == 0:
        return {"error": "not_found", "detail": "Member not found."}
    return {"ok": True}


# ── Auth: request OTP for a team member ──────────────────────────────────────

async def request_team_otp(db: AsyncIOMotorDatabase, email: str) -> dict:
    """Called from auth_service when a sign-in email is not in the users collection."""
    email  = email.strip().lower()
    member = await db["team_access"].find_one({"email": email, "status": "active"})
    if not member:
        # Tell an invited-but-unverified or blocked member why, instead of
        # "no account found". A removed (revoked) member is simply unknown.
        other = await db["team_access"].find_one(
            {"email": email, "status": {"$in": ["pending", "inactive"]}}, {"status": 1},
        )
        if other and other.get("status") == "pending":
            return {"error": "team_member_not_verified"}
        if other:
            return {"error": "account_disabled"}
        return {"error": "not_team_member"}

    otp     ="".join(secrets.choice(string.digits) for _ in range(6))
    expires = _now() + timedelta(minutes=OTP_EXPIRE_MINUTES)

    await db["team_access"].update_one(
        {"_id": member["_id"]},
        {"$set": {"otp_code": otp, "otp_expires_at": expires, "otp_attempts": 0, "updated_at": _now()}},
    )

    try:
        await send_team_access_otp_email(
            to_email=email,
            member_name=member.get("name", email),
            otp=otp,
        )
    except Exception as exc:
        logger.error("team_access.otp.email_failed email=%s error=%s", email, exc)
        return {"error": "email_send_failed"}

    return {"ok": True}


# ── Auth: verify OTP → return owner's JWT payload ────────────────────────────

async def verify_team_otp(db: AsyncIOMotorDatabase, email: str, otp_code: str) -> dict:
    """Returns the OWNER's user data so the team member gets the owner's session."""
    email  = email.strip().lower()
    member = await db["team_access"].find_one({"email": email, "status": "active"})
    if not member:
        return {"error": "not_team_member"}

    if not member.get("otp_code"):
        return {"error": "otp_not_requested"}
    if not secrets.compare_digest(str(member["otp_code"]), str(otp_code)):
        attempts = int(member.get("otp_attempts", 0)) + 1
        update = {"otp_attempts": attempts, "updated_at": _now()}
        if attempts >= 5:
            update.update({"otp_code": None, "otp_expires_at": None})
        await db["team_access"].update_one({"_id": member["_id"]}, {"$set": update})
        return {"error": "invalid_otp"}

    expires = member.get("otp_expires_at")
    if expires:
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if _now() > expires:
            return {"error": "otp_expired"}

    # Clear OTP — one-time use
    await db["team_access"].update_one(
        {"_id": member["_id"]},
        {"$set": {"otp_code": None, "otp_expires_at": None, "updated_at": _now()}},
    )

    # Fetch the owner's full user document
    owner = await db["users"].find_one({"_id": ObjectId(str(member["owner_id"]))})
    if not owner:
        return {"error": "owner_not_found"}

    return {
        "ok":             True,
        "owner":          owner,
        "member_email":   email,
        "member_name":    member.get("name", ""),
        "team_access_id": str(member["_id"]),
        "team_role":      member.get("role", "member"),
    }
