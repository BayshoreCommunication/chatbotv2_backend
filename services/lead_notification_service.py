"""
services/lead_notification_service.py
───────────────────────────────────────
Who gets the "new lead" email (Lead Email Notifications in User Settings).

By default only the account owner's signup email does. On the Advanced plan
the owner can also add up to MAX_EXTRA_EMAILS more addresses and switch any
address on or off, the signup email included.

An address only receives lead emails once it's confirmed: "Add" emails it a
confirmation link (the invite waits in PENDING_COLLECTION, which expires on
its own after LINK_EXPIRE_DAYS), and opening that link is what actually adds
it — the same way team members are invited. Ignore the link and nothing is
ever sent there.

Saved addresses live in COLLECTION, one document per address. The signup
email's on/off switch is `users.lead_email_owner_enabled` (missing = on).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ReturnDocument

from config import settings
from utils.email import send_lead_email_verify_link_email

logger = logging.getLogger(__name__)

COLLECTION = "lead_notification_emails"
PENDING_COLLECTION = "lead_notification_pending"
MAX_EXTRA_EMAILS = 5
LINK_EXPIRE_DAYS = 7
RESEND_COOLDOWN_SECONDS = 60

# Same tiers as the Apps Integration gate. past_due is included: the chatbot
# keeps answering (and capturing leads) through the grace period, so the
# team should keep getting them too.
_ADVANCED_TIERS = {"advanced", "enterprise"}
_ACCESS_STATUSES = {"active", "trialing", "past_due"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime | None) -> datetime | None:
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def _hash_token(token: str) -> str:
    # Keyed by the server secret, so a leaked database row doesn't give the
    # link away. Deterministic, so the link can be looked up by its hash.
    return hmac.new(settings.SECRET_KEY.encode(), token.encode(), hashlib.sha256).hexdigest()


def _serialize(doc: dict) -> dict:
    return {
        "id":         str(doc["_id"]),
        "email":      doc["email"],
        "verified":   bool(doc.get("verified")),
        "enabled":    bool(doc.get("enabled", True)),
        "created_at": doc.get("created_at"),
    }


def _entry_filter(company_id: str, entry_id: str) -> dict | None:
    if not ObjectId.is_valid(entry_id):
        return None
    return {"_id": ObjectId(entry_id), "company_id": company_id}


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[COLLECTION].create_index([("company_id", 1), ("email", 1)], unique=True)
    await db[PENDING_COLLECTION].create_index([("company_id", 1), ("email", 1)], unique=True)
    # MongoDB drops a pending code on its own once it has expired.
    await db[PENDING_COLLECTION].create_index("expires_at", expireAfterSeconds=0)
    await db[PENDING_COLLECTION].create_index("token_hash", sparse=True)


async def has_advanced_plan(db: AsyncIOMotorDatabase, company_id: str) -> bool:
    sub = await db["subscriptions"].find_one(
        {"company_id": company_id}, {"subscription_tier": 1, "subscription_status": 1},
    )
    return bool(
        sub
        and sub.get("subscription_tier") in _ADVANCED_TIERS
        and sub.get("subscription_status") in _ACCESS_STATUSES
    )


async def _get_owner(db: AsyncIOMotorDatabase, company_id: str) -> dict | None:
    if not ObjectId.is_valid(company_id):
        return None
    return await db["users"].find_one(
        {"_id": ObjectId(company_id)},
        {"email": 1, "company_name": 1, "lead_email_owner_enabled": 1},
    )


# ── Read ──────────────────────────────────────────────────────────────────────

async def get_settings(db: AsyncIOMotorDatabase, company_id: str) -> dict:
    owner = await _get_owner(db, company_id)
    if not owner:
        return {"error": "not_found", "detail": "Account not found."}
    available = await has_advanced_plan(db, company_id)
    cursor = db[COLLECTION].find({"company_id": company_id, "verified": True}).sort("created_at", 1)
    return {
        "available":     available,
        "owner_email":   owner.get("email"),
        # Off is only honoured on the Advanced plan (see get_recipients).
        "owner_enabled": owner.get("lead_email_owner_enabled", True) if available else True,
        "emails":        [_serialize(doc) async for doc in cursor],
        # Invited but the link hasn't been opened yet — no lead emails go here.
        "pending":       await _list_pending(db, company_id),
        "max_emails":    MAX_EXTRA_EMAILS,
    }


async def _list_pending(db: AsyncIOMotorDatabase, company_id: str) -> list[dict]:
    now = _now()
    cursor = db[PENDING_COLLECTION].find(
        {"company_id": company_id, "token_hash": {"$exists": True}},
    ).sort("sent_at", 1)
    pending = []
    async for doc in cursor:
        expires = _aware(doc.get("expires_at"))
        if expires and expires <= now:
            continue  # the TTL index removes it shortly
        pending.append({"id": str(doc["_id"]), "email": doc["email"], "expires_at": expires, "sent_at": doc.get("sent_at")})
    return pending


# ── Owner email on/off ────────────────────────────────────────────────────────

async def set_owner_enabled(db: AsyncIOMotorDatabase, company_id: str, enabled: bool) -> dict:
    await db["users"].update_one(
        {"_id": ObjectId(company_id)},
        {"$set": {"lead_email_owner_enabled": enabled, "updated_at": _now()}},
    )
    logger.info("lead_notifications.owner_toggled company_id=%s enabled=%s", company_id, enabled)
    return {"ok": True, "owner_enabled": enabled}


# ── Extra addresses ───────────────────────────────────────────────────────────

async def remove_email(db: AsyncIOMotorDatabase, company_id: str, entry_id: str) -> dict:
    query = _entry_filter(company_id, entry_id)
    if not query:
        return {"error": "not_found", "detail": "Email not found."}
    result = await db[COLLECTION].delete_one(query)
    if not result.deleted_count:
        return {"error": "not_found", "detail": "Email not found."}
    logger.info("lead_notifications.email_removed company_id=%s entry_id=%s", company_id, entry_id)
    return {"ok": True}


async def set_email_enabled(
    db: AsyncIOMotorDatabase, company_id: str, entry_id: str, enabled: bool,
) -> dict:
    query = _entry_filter(company_id, entry_id)
    if not query:
        return {"error": "not_found", "detail": "Email not found."}
    doc = await db[COLLECTION].find_one_and_update(
        query,
        {"$set": {"enabled": enabled, "updated_at": _now()}},
        return_document=ReturnDocument.AFTER,
    )
    if not doc:
        return {"error": "not_found", "detail": "Email not found."}
    return {"ok": True, "email": _serialize(doc)}


async def _check_can_add(
    db: AsyncIOMotorDatabase, company_id: str, email: str, *, count_pending: bool,
) -> dict | None:
    owner = await _get_owner(db, company_id)
    if not owner:
        return {"error": "not_found", "detail": "Account not found."}
    if email == (owner.get("email") or "").lower():
        return {"error": "is_owner_email", "detail": "This is already the account email."}
    if await db[COLLECTION].find_one({"company_id": company_id, "email": email, "verified": True}, {"_id": 1}):
        return {"error": "already_exists", "detail": "This email is already added."}
    count = await db[COLLECTION].count_documents({"company_id": company_id, "verified": True})
    if count_pending:
        # Waiting invites hold a slot too, so the limit can't be dodged by
        # sending many links at once (re-inviting the same address doesn't count twice).
        count += await db[PENDING_COLLECTION].count_documents(
            {"company_id": company_id, "email": {"$ne": email}, "token_hash": {"$exists": True}, "expires_at": {"$gt": _now()}},
        )
    if count >= MAX_EXTRA_EMAILS:
        return {"error": "limit_reached", "detail": f"You can add up to {MAX_EXTRA_EMAILS} emails."}
    return None


async def send_invite(db: AsyncIOMotorDatabase, company_id: str, email: str) -> dict:
    """"Add": email the address a confirmation link. It shows as pending until
    the link is opened; until then no lead emails go there."""
    email = email.strip().lower()
    problem = await _check_can_add(db, company_id, email, count_pending=True)
    if problem:
        return problem

    now = _now()
    pending = await db[PENDING_COLLECTION].find_one({"company_id": company_id, "email": email})
    sent = _aware((pending or {}).get("sent_at"))
    if sent and (now - sent).total_seconds() < RESEND_COOLDOWN_SECONDS:
        wait = RESEND_COOLDOWN_SECONDS - int((now - sent).total_seconds())
        return {"error": "too_soon", "detail": f"A link was just sent. Please wait {wait} seconds before sending another."}

    token = secrets.token_urlsafe(32)
    expires = now + timedelta(days=LINK_EXPIRE_DAYS)
    await db[PENDING_COLLECTION].update_one(
        {"company_id": company_id, "email": email},
        {
            "$set": {"token_hash": _hash_token(token), "expires_at": expires, "sent_at": now},
            # Leftovers from the old code-based flow on the same document.
            "$unset": {"otp_hash": "", "otp_sent_at": "", "otp_attempts": ""},
        },
        upsert=True,
    )

    owner = await _get_owner(db, company_id)
    link = f"{settings.FRONTEND_URL}/verify-lead-email?token={token}"
    try:
        await send_lead_email_verify_link_email(
            email, (owner or {}).get("company_name") or "Your team", link, LINK_EXPIRE_DAYS,
        )
    except Exception:
        logger.warning("lead_notifications.link_email_failed company_id=%s", company_id, exc_info=True)
        # Let them retry straight away rather than wait out the cooldown.
        await db[PENDING_COLLECTION].delete_one({"company_id": company_id, "email": email})
        return {"error": "email_send_failed", "detail": "Couldn't send the link. Check the address and try again."}

    doc = await db[PENDING_COLLECTION].find_one({"company_id": company_id, "email": email})
    logger.info("lead_notifications.link_sent company_id=%s", company_id)
    return {"ok": True, "pending": {"id": str(doc["_id"]), "email": email, "expires_at": expires, "sent_at": now}}


async def cancel_invite(db: AsyncIOMotorDatabase, company_id: str, pending_id: str) -> dict:
    """Withdraw an invite before it's confirmed — the link stops working."""
    if not ObjectId.is_valid(pending_id):
        return {"error": "not_found", "detail": "Invite not found."}
    result = await db[PENDING_COLLECTION].delete_one({"_id": ObjectId(pending_id), "company_id": company_id})
    if not result.deleted_count:
        return {"error": "not_found", "detail": "Invite not found."}
    return {"ok": True}


async def confirm_link(db: AsyncIOMotorDatabase, token: str) -> dict:
    """The recipient opened the link (no sign-in needed): add the address,
    switched on — lead emails start going to it from the next lead."""
    token = (token or "").strip()
    if not token:
        return {"error": "invalid_token", "detail": "This link is invalid."}
    token_hash = _hash_token(token)

    pending = await db[PENDING_COLLECTION].find_one({"token_hash": token_hash})
    if not pending:
        # Opened twice (a refresh, a mail scanner)? Say so instead of "invalid".
        done = await db[COLLECTION].find_one({"verify_token_hash": token_hash, "verified": True})
        if done:
            return {"ok": True, "already_verified": True, "email": done["email"], "company_name": await _company_name(db, done["company_id"])}
        return {"error": "invalid_token", "detail": "This link is invalid or has already been replaced by a newer one."}

    company_id = pending["company_id"]
    email = pending["email"]
    query = {"company_id": company_id, "email": email}

    expires = _aware(pending.get("expires_at"))
    if expires and _now() > expires:
        await db[PENDING_COLLECTION].delete_one(query)
        return {"error": "link_expired", "detail": "This link has expired. Ask for a new one to be sent."}

    # Re-check: the list may have filled up (or gained this address) meanwhile.
    problem = await _check_can_add(db, company_id, email, count_pending=False)
    if problem:
        if problem["error"] == "already_exists":
            await db[PENDING_COLLECTION].delete_one(query)
            return {"ok": True, "already_verified": True, "email": email, "company_name": await _company_name(db, company_id)}
        return problem

    now = _now()
    doc = await db[COLLECTION].find_one_and_update(
        query,
        {
            "$set": {"verified": True, "enabled": True, "verified_at": now, "updated_at": now, "verify_token_hash": token_hash},
            "$setOnInsert": {"company_id": company_id, "email": email, "created_at": now},
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    await db[PENDING_COLLECTION].delete_one(query)
    logger.info("lead_notifications.email_added company_id=%s entry_id=%s", company_id, doc["_id"])
    return {"ok": True, "already_verified": False, "email": email, "company_name": await _company_name(db, company_id)}


async def _company_name(db: AsyncIOMotorDatabase, company_id: str) -> str:
    owner = await _get_owner(db, company_id)
    return (owner or {}).get("company_name") or ""


# ── Used when a lead comes in ─────────────────────────────────────────────────

async def get_recipients(db: AsyncIOMotorDatabase, company_id: str) -> tuple[list[str], str]:
    """Addresses a new-lead email goes to, plus the company name for the
    greeting. Off the Advanced plan it's always just the signup email —
    settings saved while on Advanced are kept but ignored until they're back."""
    owner = await _get_owner(db, company_id)
    if not owner:
        return [], "there"
    company_name = owner.get("company_name") or "there"
    owner_email  = (owner.get("email") or "").lower()

    if not await has_advanced_plan(db, company_id):
        return ([owner_email] if owner_email else []), company_name

    # There are no on/off switches in the dashboard any more: the account
    # email always gets lead emails, and so does every confirmed extra address
    # until it's removed. (Old `enabled` / `lead_email_owner_enabled` values
    # saved by the earlier switches are ignored, so nobody stays silently off.)
    recipients: list[str] = []
    if owner_email:
        recipients.append(owner_email)
    cursor = db[COLLECTION].find(
        {"company_id": company_id, "verified": True}, {"email": 1},
    ).sort("created_at", 1)
    async for doc in cursor:
        if doc["email"] not in recipients:
            recipients.append(doc["email"])
    return recipients, company_name
