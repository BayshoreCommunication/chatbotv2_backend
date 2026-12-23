"""Mobile push notifications through the Expo push service.

The mobile app registers its Expo push token after sign-in. A device belongs to
the company it signed in to (team members sign in to the owner's company), so
every notification the dashboard bell shows is also pushed to those phones.

A device signed in by a team member stops getting pushes as soon as that member
is blocked or removed: the team_access row is re-checked on every send.
"""

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

logger = logging.getLogger(__name__)

COLLECTION = "push_devices"
EXPO_PUSH_URL = "https://exp.host/--/api/v2/push/send"
_BATCH = 100  # Expo accepts at most 100 messages per request
_TOKEN_RE = re.compile(r"^(ExponentPushToken|ExpoPushToken)\[[A-Za-z0-9_\-]+\]$")

# Strong references so fire-and-forget sends are not garbage-collected mid-flight.
_pending: set[asyncio.Task] = set()


def is_valid_token(token: str) -> bool:
    return bool(token) and bool(_TOKEN_RE.match(token))


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[COLLECTION].create_index("token", unique=True)
    await db[COLLECTION].create_index("company_id")


async def register_device(
    db: AsyncIOMotorDatabase,
    company_id: str,
    token: str,
    team_access_id: Optional[str] = None,
) -> None:
    """Attach this phone to the company. One token = one phone, so signing in
    to another account on the same phone moves it rather than duplicating it."""
    now = datetime.now(timezone.utc)
    await db[COLLECTION].update_one(
        {"token": token},
        {
            "$set": {"company_id": company_id, "team_access_id": team_access_id, "updated_at": now},
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )


async def unregister_device(db: AsyncIOMotorDatabase, company_id: str, token: str) -> None:
    await db[COLLECTION].delete_one({"token": token, "company_id": company_id})


async def _active_tokens(db: AsyncIOMotorDatabase, company_id: str) -> list[str]:
    devices = await db[COLLECTION].find(
        {"company_id": company_id}, {"token": 1, "team_access_id": 1},
    ).to_list(length=500)

    member_ids = {
        d["team_access_id"] for d in devices
        if d.get("team_access_id") and ObjectId.is_valid(str(d["team_access_id"]))
    }
    active_members: set[str] = set()
    if member_ids:
        rows = await db["team_access"].find(
            {"_id": {"$in": [ObjectId(m) for m in member_ids]}, "status": "active"}, {"_id": 1},
        ).to_list(length=None)
        active_members = {str(r["_id"]) for r in rows}

    return [
        d["token"] for d in devices
        if not d.get("team_access_id") or str(d["team_access_id"]) in active_members
    ]


async def send_to_company(
    db: AsyncIOMotorDatabase,
    company_id: str,
    title: str,
    body: str,
    data: Optional[dict[str, Any]] = None,
) -> int:
    """Push to every phone signed in to this company. Returns how many were sent.
    Phones that uninstalled the app are removed from the list."""
    tokens = await _active_tokens(db, company_id)
    if not tokens:
        return 0

    stale: list[str] = []
    sent = 0
    async with httpx.AsyncClient(timeout=10) as client:
        for i in range(0, len(tokens), _BATCH):
            batch = tokens[i:i + _BATCH]
            messages = [
                {"to": t, "title": title, "body": body, "data": data or {}, "sound": "default", "channelId": "default"}
                for t in batch
            ]
            try:
                res = await client.post(
                    EXPO_PUSH_URL, json=messages,
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                )
                tickets = (res.json() or {}).get("data") or []
            except Exception:
                logger.warning("push.send_failed company_id=%s", company_id, exc_info=True)
                continue
            for token, ticket in zip(batch, tickets):
                if ticket.get("status") == "ok":
                    sent += 1
                elif (ticket.get("details") or {}).get("error") == "DeviceNotRegistered":
                    stale.append(token)
                else:
                    logger.warning("push.ticket_error company_id=%s ticket=%s", company_id, ticket)

    if stale:
        await db[COLLECTION].delete_many({"token": {"$in": stale}})
    logger.info("push.sent company_id=%s sent=%s removed=%s", company_id, sent, len(stale))
    return sent


def send_in_background(
    db: AsyncIOMotorDatabase,
    company_id: str,
    title: str,
    body: str,
    data: Optional[dict[str, Any]] = None,
) -> None:
    """Fire and forget: a slow or failing push never delays the chat reply."""
    async def _run() -> None:
        try:
            await send_to_company(db, company_id, title, body, data)
        except Exception:
            logger.warning("push.background_failed company_id=%s", company_id, exc_info=True)

    task = asyncio.create_task(_run())
    _pending.add(task)
    task.add_done_callback(_pending.discard)
