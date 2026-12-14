"""
services/lead_notification_service.py
───────────────────────────────────────
Who gets the "new lead" email (Lead Email Notifications in User Settings).

By default only the account owner's signup email does. On the Advanced plan
the owner can also add up to MAX_EXTRA_EMAILS more addresses and switch any
address on or off, the signup email included.

An address is only saved once it's verified: "Add" emails it a one-time code
(kept in PENDING_COLLECTION, which expires on its own), and entering that
code is what actually adds it. Abandon the code and nothing is saved.

Saved addresses live in COLLECTION, one document per address. The signup
email's on/off switch is `users.lead_email_owner_enabled` (missing = on).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import string
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import ReturnDocument

from config import settings
from utils.email import send_lead_email_otp_email

logger = logging.getLogger(__name__)

COLLECTION = "lead_notification_emails"
PENDING_COLLECTION = "lead_notification_pending"
MAX_EXTRA_EMAILS = 5
OTP_EXPIRE_MINUTES = 10
OTP_RESEND_COOLDOWN_SECONDS = 60
OTP_MAX_ATTEMPTS = 5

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


def _hash_otp(company_id: str, email: str, otp: str) -> str:
    # Keyed by the server secret and the address, so a leaked database row
    # doesn't give the code away.
    return hmac.new(
        settings.SECRET_KEY.encode(), f"{company_id}:{email}:{otp}".encode(), hashlib.sha256,
    ).hexdigest()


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
        "max_emails":    MAX_EXTRA_EMAILS,
    }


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


async def _check_can_add(db: AsyncIOMotorDatabase, company_id: str, email: str) -> dict | None:
    owner = await _get_owner(db, company_id)
    if not owner:
        return {"error": "not_found", "detail": "Account not found."}
    if email == (owner.get("email") or "").lower():
        return {"error": "is_owner_email", "detail": "This is already your account email."}
    if await db[COLLECTION].find_one({"company_id": company_id, "email": email, "verified": True}, {"_id": 1}):
        return {"error": "already_exists", "detail": "This email is already added."}
    count = await db[COLLECTION].count_documents({"company_id": company_id, "verified": True})
    if count >= MAX_EXTRA_EMAILS:
        return {"error": "limit_reached", "detail": f"You can add up to {MAX_EXTRA_EMAILS} emails."}
    return None


async def send_otp(db: AsyncIOMotorDatabase, company_id: str, email: str) -> dict:
    """Step 1 of adding an address: email it a code. Nothing is saved to the
    list yet — only the pending code, which expires on its own."""
    email = email.strip().lower()
    problem = await _check_can_add(db, company_id, email)
    if problem:
        return problem

    now = _now()
    pending = await db[PENDING_COLLECTION].find_one({"company_id": company_id, "email": email})
    sent = _aware((pending or {}).get("otp_sent_at"))
    if sent and (now - sent).total_seconds() < OTP_RESEND_COOLDOWN_SECONDS:
        wait = OTP_RESEND_COOLDOWN_SECONDS - int((now - sent).total_seconds())
        return {"error": "too_soon", "detail": f"Please wait {wait} seconds before requesting a new code."}

    otp = "".join(secrets.choice(string.digits) for _ in range(6))
    await db[PENDING_COLLECTION].update_one(
        {"company_id": company_id, "email": email},
        {"$set": {
            "otp_hash":     _hash_otp(company_id, email, otp),
            "expires_at":   now + timedelta(minutes=OTP_EXPIRE_MINUTES),
            "otp_sent_at":  now,
            "otp_attempts": 0,
        }},
        upsert=True,
    )

    owner = await _get_owner(db, company_id)
    try:
        await send_lead_email_otp_email(email, (owner or {}).get("company_name") or "Your team", otp)
    except Exception:
        logger.warning("lead_notifications.otp_email_failed company_id=%s", company_id, exc_info=True)
        # Let them retry straight away rather than wait out the cooldown.
        await db[PENDING_COLLECTION].delete_one({"company_id": company_id, "email": email})
        return {"error": "email_send_failed", "detail": "Couldn't send the code. Check the address and try again."}

    logger.info("lead_notifications.otp_sent company_id=%s", company_id)
    return {"ok": True, "email": email, "expires_in_minutes": OTP_EXPIRE_MINUTES}


async def verify_otp(db: AsyncIOMotorDatabase, company_id: str, email: str, otp: str) -> dict:
    """Step 2: the right code adds the address (verified and switched on)."""
    email = email.strip().lower()
    query = {"company_id": company_id, "email": email}
    pending = await db[PENDING_COLLECTION].find_one(query)
    if not pending or not pending.get("otp_hash"):
        return {"error": "otp_not_requested", "detail": "This code has expired. Request a new one."}

    expires = _aware(pending.get("expires_at"))
    if expires and _now() > expires:
        await db[PENDING_COLLECTION].delete_one(query)
        return {"error": "otp_expired", "detail": "This code has expired. Request a new one."}

    if not hmac.compare_digest(pending["otp_hash"], _hash_otp(company_id, email, otp.strip())):
        attempts = int(pending.get("otp_attempts", 0)) + 1
        if attempts >= OTP_MAX_ATTEMPTS:
            await db[PENDING_COLLECTION].delete_one(query)
            return {"error": "otp_locked", "detail": "Too many wrong codes. Request a new one."}
        await db[PENDING_COLLECTION].update_one(query, {"$set": {"otp_attempts": attempts}})
        return {"error": "invalid_otp", "detail": "Incorrect code."}

    # Re-check: the list may have filled up (or gained this address) while
    # the code was out.
    problem = await _check_can_add(db, company_id, email)
    if problem:
        await db[PENDING_COLLECTION].delete_one(query)
        return problem

    now = _now()
    doc = await db[COLLECTION].find_one_and_update(
        query,
        {
            "$set": {"verified": True, "enabled": True, "verified_at": now, "updated_at": now},
            "$setOnInsert": {"company_id": company_id, "email": email, "created_at": now},
        },
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    await db[PENDING_COLLECTION].delete_one(query)
    logger.info("lead_notifications.email_added company_id=%s entry_id=%s", company_id, doc["_id"])
    return {"ok": True, "email": _serialize(doc)}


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

    recipients: list[str] = []
    if owner_email and owner.get("lead_email_owner_enabled", True):
        recipients.append(owner_email)
    cursor = db[COLLECTION].find(
        {"company_id": company_id, "verified": True, "enabled": True}, {"email": 1},
    ).sort("created_at", 1)
    async for doc in cursor:
        if doc["email"] not in recipients:
            recipients.append(doc["email"])
    return recipients, company_name
