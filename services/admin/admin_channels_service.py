"""
Admin view of how a company reaches its visitors: the website widget and
the Meta channels (Facebook Messenger, Instagram, WhatsApp).

Read-only and token-free — only names, ids, statuses and timestamps leave
this module.
"""
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase

from schemas.admin_channels_schema import (
    AdminChannelAccount,
    AdminChannelStatus,
    AdminCompanyChannelsResponse,
    AdminWebsiteWidgetStatus,
)
from services.apps_integration.apps_integration_service import MESSENGER_SETTINGS_COLLECTION
from services.apps_integration.channel_connections_service import CHANNEL_CONNECTIONS_COLLECTION
from services.chatbot.live_chat import CHAT_SESSIONS_COLLECTION
from services.widget_settings import COLLECTION as WIDGET_SETTINGS_COLLECTION

META_CHANNELS = ("messenger", "instagram", "whatsapp")


async def _chat_activity(db: AsyncIOMotorDatabase, company_id: str) -> dict[str, dict[str, Any]]:
    """Conversation count and latest activity per channel. Website-widget
    sessions carry no `channel` field, so they group under "website"."""
    rows = await db[CHAT_SESSIONS_COLLECTION].aggregate([
        {"$match": {"company_id": company_id}},
        {"$group": {
            "_id": {"$ifNull": ["$channel", "website"]},
            "count": {"$sum": 1},
            "last": {"$max": "$updated_at"},
        }},
    ]).to_list(length=None)

    activity: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = row["_id"] if row["_id"] in META_CHANNELS else "website"
        slot = activity.setdefault(key, {"count": 0, "last": None})
        slot["count"] += row.get("count", 0)
        last = row.get("last")
        if last and (slot["last"] is None or last > slot["last"]):
            slot["last"] = last
    return activity


async def get_company_channels(db: AsyncIOMotorDatabase, company_id: str) -> AdminCompanyChannelsResponse:
    activity = await _chat_activity(db, company_id)

    widget_doc = await db[WIDGET_SETTINGS_COLLECTION].find_one(
        {"company_id": company_id}, {"embed_type": 1, "updated_at": 1}
    )
    website_activity = activity.get("website", {})
    website = AdminWebsiteWidgetStatus(
        customized=widget_doc is not None,
        embed_type=(widget_doc or {}).get("embed_type"),
        settings_updated_at=(widget_doc or {}).get("updated_at"),
        conversations=website_activity.get("count", 0),
        last_chat_at=website_activity.get("last"),
    )

    accounts: dict[str, list[AdminChannelAccount]] = {c: [] for c in META_CHANNELS}
    cursor = db[CHANNEL_CONNECTIONS_COLLECTION].find(
        {"company_id": company_id},
        {"channel": 1, "external_id": 1, "page_name": 1, "status": 1, "connected_at": 1},
    )
    async for doc in cursor:
        channel = doc.get("channel")
        if channel not in accounts:
            continue
        status = doc.get("status") or "active"
        accounts[channel].append(AdminChannelAccount(
            name=doc.get("page_name") or "",
            external_id=str(doc.get("external_id") or ""),
            status=status if status in ("active", "disconnected", "token_expired") else "active",
            connected_at=doc.get("connected_at"),
        ))

    # Legacy single-Page Messenger connection (still live) — count it unless
    # the same Page is already listed from channel_connections.
    legacy = await db[MESSENGER_SETTINGS_COLLECTION].find_one(
        {"company_id": company_id},
        {"page_id": 1, "page_name": 1, "access_token": 1, "created_at": 1, "updated_at": 1},
    )
    if legacy and legacy.get("page_id") and legacy.get("access_token"):
        page_id = str(legacy["page_id"])
        if not any(a.external_id == page_id for a in accounts["messenger"]):
            accounts["messenger"].append(AdminChannelAccount(
                name=legacy.get("page_name") or "",
                external_id=page_id,
                status="active",
                connected_at=legacy.get("created_at") or legacy.get("updated_at"),
            ))

    channels = []
    for channel in META_CHANNELS:
        # Active accounts first, newest first within each group.
        rows = sorted(
            accounts[channel],
            key=lambda a: (a.status != "active", -(a.connected_at.timestamp() if a.connected_at else 0)),
        )
        act = activity.get(channel, {})
        channels.append(AdminChannelStatus(
            channel=channel,
            accounts=rows,
            conversations=act.get("count", 0),
            last_chat_at=act.get("last"),
        ))

    return AdminCompanyChannelsResponse(company_id=company_id, website=website, channels=channels)
