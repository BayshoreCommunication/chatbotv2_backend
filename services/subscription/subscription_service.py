"""
services/subscription/subscription_service.py
───────────────────────────────────────────────
All Stripe + MongoDB subscription business logic.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

import stripe
from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase

from config import settings
from model.subscription_model import CONVERSATION_LIMITS, GRACE_PERIOD_DAYS, HARD_REMINDER_AFTER_DAYS
from services import notification_service
from services.chatbot.company_context import invalidate_context
from utils.email import (
    send_cancellation_received_email,
    send_chatbot_overdue_email,
    send_payment_due_email,
    send_payment_hard_reminder_email,
    send_payment_received_email,
    send_plan_changed_email,
    send_subscription_confirmed_email,
    send_subscription_ended_email,
    send_subscription_ending_soon_email,
    send_visitor_limit_reached_email,
)

VISITOR_COUNTS_COLLECTION = "subscription_visitor_counts"

# How far ahead of a canceled subscription's period end to send the
# "ends tomorrow" warning email. The reminder loop (see
# send_ending_soon_reminders) runs hourly, so this just needs to be wide
# enough that no run misses a subscription — not an exact 24h boundary.
ENDING_SOON_REMINDER_WINDOW = timedelta(hours=24)

logger = logging.getLogger(__name__)

# "enterprise" has no fixed price here — it's custom-priced and negotiated
# directly with sales (see create_checkout_session, which rejects self-serve
# checkout for that tier with a "contact_sales" error).
# Ids come from settings (STRIPE_PRICE_* in .env) so test and live mode can
# each use their own prices without a code change.
PRICE_MAP: dict[str, str] = {
    "free:monthly":          settings.STRIPE_PRICE_FREE,
    "free:annual":           settings.STRIPE_PRICE_FREE,
    "professional:monthly":  settings.STRIPE_PRICE_PROFESSIONAL_MONTHLY,
    "professional:annual":   settings.STRIPE_PRICE_PROFESSIONAL_ANNUAL,
    "advanced:monthly":      settings.STRIPE_PRICE_ADVANCED_MONTHLY,
    "advanced:annual":       settings.STRIPE_PRICE_ADVANCED_ANNUAL,
}

# New brand-new subscriptions to these tiers get a free trial before the
# first real charge — Stripe bills the saved card automatically once it
# ends, no separate "free" plan needed. Existing subscribers switching
# plans (change_subscription_plan) never get a trial — full price applies
# immediately, same as today.
TRIAL_DAYS = 14
TRIAL_ELIGIBLE_TIERS: set[str] = {"professional", "advanced"}

PLAN_TRAIN_LIMITS: dict[str, int] = {
    "free":         5,
    "professional": 20,
    "advanced":     100,
    "enterprise":   100,   # custom contract may override manually
}

# "starter" was renamed to "free", and the old fixed-price "enterprise" tier
# ($99/999, price IDs above) was renamed to "advanced" — "enterprise" now
# means the new custom-priced, contact-sales-only tier. Normalize old tier
# values found in existing Stripe metadata / subscription docs onto the
# current names.
_LEGACY_TIER_ALIASES: dict[str, str] = {"starter": "free", "enterprise": "advanced"}


def _normalize_tier(tier: str | None) -> str:
    if not tier:
        return "professional"
    return _LEGACY_TIER_ALIASES.get(tier, tier)


def _mark_free_trial_used(doc: dict, existing_tier: str | None, tier: str) -> None:
    """
    Permanently flag a company's one-time free-tier conversation allotment as
    consumed once it moves off the "free" plan onto a paid tier — so it can
    never be re-granted by downgrading back to "free" later.
    """
    if existing_tier == "free" and tier != "free":
        doc["free_trial_used"] = True


def _apply_free_tier_trial(doc: dict, tier: str) -> None:
    """
    The "free" tier is the company's one-time, one-month free trial. Stamp
    trial_start/trial_end from the plan's billing period and immediately mark
    the allotment as used — it is granted exactly once per company.
    """
    if tier == "free":
        doc["trial_start"]     = doc.get("current_period_start")
        doc["trial_end"]       = doc.get("current_period_end")
        doc["free_trial_used"] = True


# ── Helpers ───────────────────────────────────────────────────────────────────

# Customers already confirmed to exist under the current key, so the check
# costs one Stripe call per customer per process rather than per request.
_verified_customer_ids: set[str] = set()


def _stripe_customer_missing(customer_id: str) -> bool:
    """True if the customer does not exist under the current Stripe key (e.g. a
    test-mode ID left in the database after switching to live) or was deleted."""
    if customer_id in _verified_customer_ids:
        return False
    try:
        customer = stripe.Customer.retrieve(customer_id)
    except stripe.InvalidRequestError as e:
        return getattr(e, "code", None) == "resource_missing"
    if getattr(customer, "deleted", False):
        return True
    _verified_customer_ids.add(customer_id)
    return False


def _awaiting_card(sub: Any) -> bool:
    """A self-serve trial whose card the customer has not confirmed yet (its
    setup intent is still open, e.g. after a declined card). A trial granted
    by an admin (metadata granted_trial="true") runs without a card, so it
    counts as a live trial even though Stripe still attaches a setup intent
    for the card the customer may add later."""
    if getattr(sub, "status", None) != "trialing" or not getattr(sub, "pending_setup_intent", None):
        return False
    return _read_metadata(sub).get("granted_trial") != "true"


def _trial_awaiting_card(sub_id: str) -> bool:
    """True if the subscription is a trial whose card was never confirmed (its
    setup intent is still pending, e.g. after a declined card). The company has
    not finished subscribing, so checkout may be retried with another card."""
    try:
        sub = stripe.Subscription.retrieve(sub_id)
    except stripe.StripeError:
        return False
    return _awaiting_card(sub)


async def drop_stale_stripe_customer(
    db: AsyncIOMotorDatabase,
    company_id: str,
    customer_id: str | None,
) -> bool:
    """
    If the stored Stripe customer no longer exists in the current Stripe mode,
    clear the stored Stripe IDs and mark the subscription canceled, so the
    company can subscribe again and a fresh customer is created. Returns True
    when the stored customer was stale.
    """
    if not customer_id:
        return False
    stripe.api_key = settings.STRIPE_SECRET_KEY
    if not _stripe_customer_missing(customer_id):
        return False

    logger.warning(
        "subscription.stale_customer.cleared company_id=%s customer_id=%s",
        company_id, customer_id,
    )
    await db["subscriptions"].update_one(
        {"company_id": company_id, "stripe_customer_id": customer_id},
        {
            "$set": {
                "subscription_status": "canceled",
                "updated_at":          datetime.now(timezone.utc),
            },
            "$unset": {"stripe_customer_id": "", "stripe_subscription_id": ""},
        },
    )
    return True

def _stripe_ts(ts: int | None) -> datetime | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _to_object_id(company_id: str):
    try:
        return ObjectId(company_id)
    except Exception:
        return company_id


def _field(obj: Any, key: str) -> Any:
    """Read a key from a StripeObject or a plain dict; None when absent."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _invoice_subscription_id(invoice: Any) -> str | None:
    """Subscription id an invoice belongs to.

    Stripe's "Basil" API version (2025-03-31+) removed the top-level
    `invoice.subscription`; it now lives at
    `invoice.parent.subscription_details.subscription`. Older API versions
    still send the top-level field, so check both.
    """
    details = _field(_field(invoice, "parent"), "subscription_details")
    sub = _field(details, "subscription") or _field(invoice, "subscription")
    if sub is not None and not isinstance(sub, str):
        sub = _field(sub, "id")   # expanded Subscription object
    return sub or None


def _invoice_service_period(invoice: Any) -> tuple[int | None, int | None]:
    """The billing period an invoice pays for, as (start, end) timestamps.

    For a renewal invoice, `invoice.period_start` / `period_end` are the period
    that just ENDED (e.g. the trial), not the one being paid for. The new
    period is on the invoice's subscription line items, so read it there and
    only fall back to the invoice-level fields when there are no lines.
    """
    lines = _field(_field(invoice, "lines"), "data") or []
    starts, ends = [], []
    for line in lines:
        period = _field(line, "period")
        start, end = _field(period, "start"), _field(period, "end")
        if start is not None and end is not None:
            starts.append(start)
            ends.append(end)
    if starts:
        return min(starts), max(ends)
    return _field(invoice, "period_start"), _field(invoice, "period_end")


_LIVE_STATUSES = ("active", "trialing", "past_due")


def _is_stale_subscription_event(existing_doc: dict | None, sub_id: str) -> bool:
    """A company has exactly one subscription doc, so a webhook about some
    *other* still-live paid subscription (e.g. a leftover duplicate) must not
    overwrite or cancel it. A free-tier stored sub is excluded on purpose: a
    paid sub taking over from it is the normal upgrade path."""
    if not existing_doc:
        return False
    stored_id = existing_doc.get("stripe_subscription_id")
    if not stored_id or stored_id == sub_id:
        return False
    if _normalize_tier(existing_doc.get("subscription_tier")) == "free":
        return False
    return existing_doc.get("subscription_status") in _LIVE_STATUSES


async def _get_company_contact(
    db: AsyncIOMotorDatabase, company_id: str,
) -> tuple[str | None, str | None]:
    """Returns (email, company_name) for a company — used by every
    subscription lifecycle email so there's one place that knows where that
    info lives."""
    user = await db["users"].find_one(
        {"_id": _to_object_id(company_id)}, {"email": 1, "company_name": 1},
    )
    if not user:
        return None, None
    return user.get("email"), user.get("company_name")


async def _notify_plan_changed(
    db: AsyncIOMotorDatabase,
    company_id: str,
    tier: str,
    billing_cycle: str,
    amount_charged: float | None,
    currency: str,
    scheduled: bool,
    effective_at: datetime | None,
) -> None:
    """
    Best-effort — same reasoning as every other lifecycle email here: don't
    let a Resend hiccup fail the plan-change call itself. Only call this once
    the outcome is definitively known (already-charged or genuinely
    scheduled) — never while a payment confirmation is still pending on the
    frontend, since the switch hasn't actually happened yet at that point.
    """
    email, company_name = await _get_company_contact(db, company_id)
    if not email:
        return
    try:
        await send_plan_changed_email(
            email, company_name or "there", tier, billing_cycle,
            amount_charged, currency, scheduled, effective_at,
        )
    except Exception:
        logger.warning(
            "subscription.change_plan.email_failed company_id=%s", company_id, exc_info=True,
        )


# ── Visitor limit gate ───────────────────────────────────────────────────────
# Shared across every channel — routers/chat_router.py's chat() is the single
# endpoint all of them funnel through (the widget calls it directly; Messenger/
# Instagram/WhatsApp reach it via services.apps_integration's get_ai_reply, which
# posts to this same /chat/{company_id} route) — so gating there covers all four
# without duplicating this logic per channel.

async def _reset_usage_for_company(db: AsyncIOMotorDatabase, company_id: str) -> None:
    """Fresh start for a new billing period or a plan change: zero the visitor
    counter, clear the 'limit reached' flag so a future cap-out notifies
    again, and forget every visitor counted so far so returning visitors
    count as new again next period."""
    await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": {"conversations_used": 0, "limit_reached_notified_at": None}},
    )
    await db[VISITOR_COUNTS_COLLECTION].delete_many({"company_id": company_id})


async def _notify_visitor_limit_reached(db: AsyncIOMotorDatabase, company_id: str) -> None:
    """Best-effort — fires exactly once per billing period (claimed atomically
    via limit_reached_notified_at); every subsequent blocked visitor in the
    same period is a no-op here."""
    claimed = await db["subscriptions"].find_one_and_update(
        {"company_id": company_id, "limit_reached_notified_at": None},
        {"$set": {"limit_reached_notified_at": datetime.now(timezone.utc)}},
    )
    if not claimed:
        return

    await notification_service.create_visitor_limit_reached_notification(db, company_id)

    email, company_name = await _get_company_contact(db, company_id)
    if email:
        try:
            await send_visitor_limit_reached_email(email, company_name or "there")
        except Exception:
            logger.warning(
                "subscription.visitor_limit.email_failed company_id=%s", company_id, exc_info=True,
            )


async def check_and_count_visitor(
    db: AsyncIOMotorDatabase, company_id: str, channel: str, visitor_key: str,
) -> bool:
    """Gate + counter for the visitor cap, called once per inbound message
    from chat_router.chat() before it invokes the AI agent.

    Returns True if this visitor may get an AI reply — either they were
    already counted this billing period (continuing an existing conversation,
    so every later message from them is free), or they're brand new and the
    company is still under its plan's visitor_limit (counted here, for the
    first time).

    Returns False only for a brand-new visitor once the cap has already been
    reached that period — the caller should show a generic fallback message
    instead of routing to the AI. Never raises: a Mongo hiccup fails open
    (True) so an outage never blocks real customers from chatting.
    """
    key = f"{company_id}:{channel}:{visitor_key}"
    try:
        already_counted = await db[VISITOR_COUNTS_COLLECTION].find_one({"_id": key}, {"_id": 1})
        if already_counted:
            return True

        sub = await db["subscriptions"].find_one(
            {"company_id": company_id}, {"conversation_limit": 1, "conversations_used": 1},
        )
        limit = sub.get("conversation_limit") if sub else CONVERSATION_LIMITS["free"]
        used  = sub.get("conversations_used", 0) if sub else 0

        if limit is not None and used >= limit:
            await _notify_visitor_limit_reached(db, company_id)
            return False

        # Atomic claim — only the caller whose update actually inserts this
        # key also gets to increment the counter, so concurrent first
        # messages from different visitors can't double-count one visitor.
        result = await db[VISITOR_COUNTS_COLLECTION].update_one(
            {"_id": key},
            {"$setOnInsert": {
                "company_id": company_id, "channel": channel,
                "counted_at": datetime.now(timezone.utc),
            }},
            upsert=True,
        )
        if result.upserted_id is not None:
            await db["subscriptions"].update_one(
                {"company_id": company_id}, {"$inc": {"conversations_used": 1}},
            )
        return True
    except Exception:
        logger.warning(
            "subscription.visitor_gate.check_failed company_id=%s channel=%s",
            company_id, channel, exc_info=True,
        )
        return True


def _extract_payment_confirmation(
    invoice: Any, fallback_subscription: Any = None,
) -> tuple[str | None, str, bool]:
    """
    Returns (client_secret, intent_kind, requires_payment) for a Stripe
    invoice. `confirmation_secret` (Stripe's "Basil" API, replacing the old
    `payment_intent` field) can wrap either a PaymentIntent or a SetupIntent
    (e.g. a $0-due invoice still needs a payment method saved) — its `type`
    says which the frontend must confirm against. If the invoice carries no
    confirmation_secret at all (e.g. ending a trial produced a genuinely $0
    invoice with nothing to confirm), falls back to `fallback_subscription`'s
    own `pending_setup_intent`, same as create_subscription_intent's path.
    """
    invoice_status = getattr(invoice, "status", None) if invoice else None
    confirmation_secret = getattr(invoice, "confirmation_secret", None) if invoice else None
    client_secret = getattr(confirmation_secret, "client_secret", None) if confirmation_secret else None
    intent_kind = "payment"

    if client_secret:
        if getattr(confirmation_secret, "type", None) == "setup_intent":
            intent_kind = "setup"
    elif fallback_subscription is not None:
        pending_setup_intent = getattr(fallback_subscription, "pending_setup_intent", None)
        setup_secret = getattr(pending_setup_intent, "client_secret", None) if pending_setup_intent else None
        if setup_secret:
            client_secret = setup_secret
            intent_kind = "setup"

    requires_payment = bool(client_secret) and invoice_status != "paid"
    return client_secret, intent_kind, requires_payment


def _read_metadata(obj: Any) -> dict:
    """Safely read metadata from a Stripe object into a plain dict."""
    raw = getattr(obj, "metadata", None)
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    # StripeObject — convert via to_dict if available, else iterate keys
    try:
        return dict(raw.to_dict()) if hasattr(raw, "to_dict") else {k: raw[k] for k in raw}
    except Exception:
        return {}


def _period_bounds(sub: Any) -> tuple[datetime | None, datetime | None]:
    """
    Stripe moved `current_period_start` / `current_period_end` from the
    Subscription object onto each SubscriptionItem (API versions
    2025-03-31+). Check both locations so this works either way.
    """
    start = getattr(sub, "current_period_start", None)
    end   = getattr(sub, "current_period_end", None)
    if start is None or end is None:
        items_list = getattr(sub, "items", None)
        items_data = getattr(items_list, "data", []) if items_list else []
        if items_data:
            item = items_data[0]
            start = start if start is not None else getattr(item, "current_period_start", None)
            end   = end   if end   is not None else getattr(item, "current_period_end", None)
    return _stripe_ts(start), _stripe_ts(end)


def _sub_doc_from_stripe(
    company_id: str,
    sub: Any,
    tier: str,
    billing_cycle: str,
    payment_amount: float,
    currency: str,
) -> dict:
    now = datetime.now(timezone.utc)
    try:
        price_id = sub["items"].data[0].price.id if sub["items"].data else None
    except Exception:
        price_id = None
    period_start, period_end = _period_bounds(sub)
    return {
        "company_id":             company_id,
        "stripe_customer_id":     getattr(sub, "customer", None),
        "stripe_subscription_id": getattr(sub, "id", None),
        "stripe_price_id":        price_id,
        "subscription_tier":      tier,
        "billing_cycle":          billing_cycle,
        "payment_amount":         payment_amount,
        "currency":               currency,
        "conversation_limit":     CONVERSATION_LIMITS.get(tier),
        "subscription_status":    getattr(sub, "status", "active"),
        "cancel_at_period_end":   getattr(sub, "cancel_at_period_end", False),
        "collection_method":      getattr(sub, "collection_method", None) or "charge_automatically",
        "canceled_at":            _stripe_ts(getattr(sub, "canceled_at", None)),
        "ended_at":               _stripe_ts(getattr(sub, "ended_at", None)),
        "current_period_start":   period_start,
        "current_period_end":     period_end,
        "trial_start":            _stripe_ts(getattr(sub, "trial_start", None)),
        "trial_end":              _stripe_ts(getattr(sub, "trial_end", None)),
        "updated_at":             now,
    }


async def _sync_users_doc(
    db: AsyncIOMotorDatabase,
    company_id: str,
    status: str,
    tier: str,
    period_end: datetime | None,
    period_start: datetime | None = None,
) -> None:
    # "past_due" is included here so the dashboard (which gates on
    # is_subscribed) stays fully reachable through the whole grace period —
    # and even after it lapses into "overdue". Only the chat-answering path
    # ever checks the separate is_overdue flag; the dashboard never does.
    is_active = status in ("active", "trialing", "past_due")
    # _sync_users_doc is only called when a real Stripe subscription exists
    # (checkout / subscription / invoice webhooks), so any "active" status
    # here means a paid plan — regardless of which tier it's labeled.
    has_paid  = status == "active"
    now       = datetime.now(timezone.utc)
    fields: dict = {
        "is_subscribed":            is_active,
        "has_paid_subscription":    has_paid,
        "subscription_type":        tier,
        "subscription_end_date":    period_end,
        "train_data.update_limit":  PLAN_TRAIN_LIMITS.get(tier, 10),
        "updated_at":               now,
    }
    if period_start:
        fields["subscription_start_date"] = period_start
    # A live paid/trial subscription always means the chatbot is allowed to
    # answer again (undoes the block set by _on_subscription_deleted or the
    # overdue cutoff).
    if status in ("active", "trialing"):
        fields["chatbot_overdue"] = False

    user_oid = _to_object_id(company_id)
    result = await db["users"].update_one({"_id": user_oid}, {"$set": fields})
    if status in ("active", "trialing"):
        invalidate_context(company_id)
    logger.info(
        "subscription.sync_user company_id=%s status=%s tier=%s matched=%s",
        company_id, status, tier, result.matched_count,
    )
    if result.matched_count == 0:
        logger.warning(
            "subscription.sync_user.no_match company_id=%s user_oid=%s — "
            "user document not found; check ObjectId conversion",
            company_id, user_oid,
        )


# ── Public API ────────────────────────────────────────────────────────────────

async def create_subscription_intent(
    db: AsyncIOMotorDatabase,
    company_id: str,
    tier: str,
    billing_cycle: str,
) -> dict:
    """
    Fully custom signup flow for a brand-new subscriber with no payment
    method on file yet. Creates the Stripe customer (if needed) and a
    Subscription in 'default_incomplete' state, returning a PaymentIntent
    client_secret that the frontend confirms via Stripe Elements
    (PaymentElement) — no redirect to Stripe Checkout.

    For a free ($0) plan, Stripe finalizes the invoice with nothing to
    charge, so there's no payment_intent — the caller should treat
    requires_payment=False as already-complete and just wait for the
    webhook to sync MongoDB.

    professional/advanced get TRIAL_DAYS free before the first real charge
    (trial_settings cancels the subscription if no card is on file by the
    time the trial ends, so it never silently lapses into unpaid access).
    A trial invoice totals $0, so Stripe doesn't return a PaymentIntent for
    it — instead it creates a pending SetupIntent to collect and save the
    card for when billing actually starts. The caller gets that back as
    intent_kind="setup" instead of "payment" so the frontend can call the
    matching Stripe.js confirm method.

    Existing subscribers switching plans should use
    change_subscription_plan instead, which reuses their saved card.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY
    tier = _normalize_tier(tier)
    logger.info("subscription.create_intent.start company_id=%s tier=%s cycle=%s", company_id, tier, billing_cycle)

    price_key = f"{tier}:{billing_cycle}"
    price_id  = PRICE_MAP.get(price_key)
    if not price_id:
        logger.error("subscription.create_intent.invalid_plan key=%s", price_key)
        return {"error": "invalid_plan", "detail": f"Unknown plan: {price_key}"}

    existing        = await db["subscriptions"].find_one({"company_id": company_id})
    if await drop_stale_stripe_customer(db, company_id, (existing or {}).get("stripe_customer_id")):
        existing = await db["subscriptions"].find_one({"company_id": company_id})
    customer_id     = (existing or {}).get("stripe_customer_id")
    existing_sub_id = (existing or {}).get("stripe_subscription_id")

    # A paying customer must switch plans via change_subscription_plan —
    # creating a second subscription would leave both billing in parallel.
    if (
        existing
        and existing_sub_id
        and _normalize_tier(existing.get("subscription_tier")) != "free"
        and existing.get("subscription_status") in _LIVE_STATUSES
        and not _trial_awaiting_card(existing_sub_id)
    ):
        logger.warning(
            "subscription.create_intent.already_subscribed company_id=%s sub_id=%s",
            company_id, existing_sub_id,
        )
        return {
            "error": "already_subscribed",
            "detail": "This account already has an active subscription — use change plan instead.",
        }

    # Before creating a new Stripe subscription, check whether there is already
    # an incomplete or trialing subscription for the same plan. Reusing it means
    # the checkout page can be refreshed without firing a new set of webhook
    # events each time.
    if existing_sub_id:
        try:
            prev = stripe.Subscription.retrieve(
                existing_sub_id,
                expand=["latest_invoice.confirmation_secret", "pending_setup_intent"],
            )
            if prev.status in ("incomplete", "trialing"):
                prev_meta   = _read_metadata(prev)
                same_plan   = (
                    prev_meta.get("tier") == tier
                    and prev_meta.get("billing_cycle") == billing_cycle
                )
                if same_plan:
                    li     = prev.latest_invoice
                    cs_obj = getattr(li, "confirmation_secret", None) if li else None
                    cs     = getattr(cs_obj, "client_secret", None) if cs_obj else None
                    kind   = "payment"
                    if not cs:
                        psi  = getattr(prev, "pending_setup_intent", None)
                        pcs  = getattr(psi, "client_secret", None) if psi else None
                        if pcs:
                            cs, kind = pcs, "setup"
                    if cs:
                        logger.info(
                            "subscription.create_intent.reuse company_id=%s sub_id=%s intent_kind=%s",
                            company_id, existing_sub_id, kind,
                        )
                        return {
                            "subscription_id":  prev.id,
                            "client_secret":    cs,
                            "requires_payment": True,
                            "intent_kind":      kind,
                        }
                elif _awaiting_card(prev):
                    # A trial whose card was never confirmed, now being swapped
                    # for another plan: move that trial onto the new price and
                    # reuse its pending card setup, rather than leaving it next
                    # to a second subscription.
                    updated = stripe.Subscription.modify(
                        prev.id,
                        items=[{"id": prev["items"].data[0].id, "price": price_id}],
                        proration_behavior="none",
                        metadata={"company_id": company_id, "tier": tier, "billing_cycle": billing_cycle},
                        expand=["pending_setup_intent"],
                    )
                    psi = getattr(updated, "pending_setup_intent", None)
                    pcs = getattr(psi, "client_secret", None) if psi else None
                    if pcs:
                        logger.info(
                            "subscription.create_intent.trial_plan_swapped company_id=%s sub_id=%s",
                            company_id, prev.id,
                        )
                        return {
                            "subscription_id":  updated.id,
                            "client_secret":    pcs,
                            "requires_payment": True,
                            "intent_kind":      "setup",
                        }
        except stripe.StripeError as reuse_err:
            logger.warning(
                "subscription.create_intent.reuse_check_failed sub_id=%s error=%s — creating fresh",
                existing_sub_id, reuse_err,
            )

    try:
        if not customer_id:
            user = await db["users"].find_one({"_id": _to_object_id(company_id)}, {"email": 1})
            customer = stripe.Customer.create(
                email=(user or {}).get("email"),
                metadata={"company_id": company_id},
            )
            customer_id = customer.id
            logger.info(
                "subscription.create_intent.customer_created company_id=%s customer_id=%s",
                company_id, customer_id,
            )

        subscription_kwargs: dict[str, Any] = {
            "customer":         customer_id,
            "items":            [{"price": price_id}],
            "payment_behavior": "default_incomplete",
            "payment_settings": {
                "save_default_payment_method": "on_subscription",
                # Must match the payment_method_types restriction set on the
                # Stripe Elements form — omitting this causes a mismatch error
                # ("automatic payment methods … cannot be confirmed through the
                # API configured with payment_method_types").
                "payment_method_types": ["card"],
            },
            "expand":           ["latest_invoice.confirmation_secret", "pending_setup_intent"],
            "metadata":         {"company_id": company_id, "tier": tier, "billing_cycle": billing_cycle},
        }
        trial_already_used = bool((existing or {}).get("free_trial_used", False))
        granting_trial = tier in TRIAL_ELIGIBLE_TIERS and not trial_already_used
        if granting_trial:
            subscription_kwargs["trial_period_days"] = TRIAL_DAYS
            subscription_kwargs["trial_settings"] = {
                "end_behavior": {"missing_payment_method": "cancel"},
            }

        subscription = stripe.Subscription.create(**subscription_kwargs)

        # Stripe's "Basil" API version (2025-03-31+) removed `payment_intent`
        # from Invoice objects (to support partial payments) — the
        # replacement is `confirmation_secret`, which gives the client_secret
        # directly without needing a separate PaymentIntent lookup.
        latest_invoice = subscription.latest_invoice
        confirmation_secret = getattr(latest_invoice, "confirmation_secret", None) if latest_invoice else None
        client_secret = getattr(confirmation_secret, "client_secret", None) if confirmation_secret else None
        intent_kind = "payment"

        if not client_secret:
            pending_setup_intent = getattr(subscription, "pending_setup_intent", None)
            setup_secret = getattr(pending_setup_intent, "client_secret", None) if pending_setup_intent else None
            if setup_secret:
                client_secret = setup_secret
                intent_kind = "setup"

        logger.info(
            "subscription.create_intent.ok company_id=%s tier=%s sub_id=%s requires_payment=%s intent_kind=%s",
            company_id, tier, subscription.id, bool(client_secret), intent_kind,
        )
        return {
            "subscription_id":  subscription.id,
            "client_secret":    client_secret,
            "requires_payment": bool(client_secret),
            "intent_kind":      intent_kind,
        }
    except stripe.StripeError as e:
        logger.error("subscription.create_intent.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def create_checkout_session(
    db: AsyncIOMotorDatabase,
    company_id: str,
    tier: str,
    billing_cycle: str,
    success_url: str,
    cancel_url: str,
) -> dict:
    """
    Note: tier="enterprise" always normalizes to "advanced" here (see
    _LEGACY_TIER_ALIASES) and there is intentionally no PRICE_MAP entry for
    the real "enterprise" tier — it's custom-priced and set manually after a
    sales conversation, never purchasable through self-serve checkout.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY
    tier = _normalize_tier(tier)
    logger.info("subscription.checkout.start company_id=%s tier=%s cycle=%s", company_id, tier, billing_cycle)

    price_key = f"{tier}:{billing_cycle}"
    price_id  = PRICE_MAP.get(price_key)
    if not price_id:
        logger.error("subscription.checkout.invalid_plan key=%s", price_key)
        return {"error": "invalid_plan", "detail": f"Unknown plan: {price_key}"}

    existing    = await db["subscriptions"].find_one({"company_id": company_id}, {"stripe_customer_id": 1})
    customer_id = (existing or {}).get("stripe_customer_id")
    logger.info("subscription.checkout.existing_customer customer_id=%s", customer_id)

    session_kwargs: dict[str, Any] = {
        "mode":              "subscription",
        "line_items":        [{"price": price_id, "quantity": 1}],
        "success_url":       success_url,
        "cancel_url":        cancel_url,
        "metadata":          {"company_id": company_id, "tier": tier, "billing_cycle": billing_cycle},
        "subscription_data": {"metadata": {"company_id": company_id, "tier": tier, "billing_cycle": billing_cycle}},
    }
    if tier in TRIAL_ELIGIBLE_TIERS:
        session_kwargs["subscription_data"]["trial_period_days"] = TRIAL_DAYS
        session_kwargs["subscription_data"]["trial_settings"] = {
            "end_behavior": {"missing_payment_method": "cancel"},
        }
        # Checkout (unlike Elements) needs this explicitly or it won't
        # collect a card at all during a $0-due trial signup.
        session_kwargs["payment_method_collection"] = "always"
    if customer_id:
        session_kwargs["customer"] = customer_id
    else:
        user = await db["users"].find_one({"_id": _to_object_id(company_id)}, {"email": 1})
        if user and user.get("email"):
            session_kwargs["customer_email"] = user["email"]
            logger.info("subscription.checkout.prefill_email email=%s", user["email"])

    try:
        session = stripe.checkout.Session.create(**session_kwargs)
        logger.info("subscription.checkout.session_created company_id=%s session_id=%s url=%s",
                    company_id, session.id, session.url)
        return {"checkout_url": session.url}
    except stripe.StripeError as e:
        logger.error("subscription.checkout.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def _void_open_upgrade_invoices(customer_id: str) -> None:
    """Void unpaid plan-upgrade top-up invoices left behind by abandoned attempts."""
    try:
        open_invoices = stripe.Invoice.list(customer=customer_id, status="open", limit=20)
    except stripe.StripeError:
        logger.warning("subscription.upgrade.list_open_failed customer_id=%s", customer_id, exc_info=True)
        return
    for inv in open_invoices.data:
        if _read_metadata(inv).get("kind") != "plan_upgrade":
            continue
        try:
            stripe.Invoice.void_invoice(inv.id)
            logger.info("subscription.upgrade.stale_invoice_voided invoice_id=%s", inv.id)
        except stripe.StripeError:
            logger.warning("subscription.upgrade.void_failed invoice_id=%s", inv.id, exc_info=True)


async def _apply_plan_upgrade(db: AsyncIOMotorDatabase, invoice: Any) -> None:
    """Switch the subscription to the upgraded price once its top-up invoice
    is paid. Safe to call from both the immediate-pay path and the
    invoice.payment_succeeded webhook — an atomic claim on the invoice id
    makes the second call a no-op."""
    meta       = _read_metadata(invoice)
    sub_id     = meta.get("subscription_id")
    price_id   = meta.get("price_id")
    company_id = meta.get("company_id")
    tier       = meta.get("tier")
    cycle      = meta.get("billing_cycle") or "monthly"
    invoice_id = getattr(invoice, "id", None)
    if not (sub_id and price_id and company_id and tier and invoice_id):
        logger.warning("subscription.upgrade.apply.missing_metadata invoice_id=%s meta=%s", invoice_id, meta)
        return

    claimed = await db["subscriptions"].find_one_and_update(
        {"company_id": company_id, "last_upgrade_invoice_id": {"$ne": invoice_id}},
        {"$set": {"last_upgrade_invoice_id": invoice_id}},
    )
    if not claimed:
        logger.info("subscription.upgrade.apply.already_done invoice_id=%s", invoice_id)
        return

    try:
        sub     = stripe.Subscription.retrieve(sub_id)
        item_id = sub["items"]["data"][0]["id"]
        stripe.Subscription.modify(
            sub_id,
            items=[{"id": item_id, "price": price_id}],
            proration_behavior="none",   # billing_cycle_anchor left unset — renewal date unchanged
            metadata={"company_id": company_id, "tier": tier, "billing_cycle": cycle},
        )
    except stripe.StripeError:
        # Let a later webhook retry take another go.
        await db["subscriptions"].update_one(
            {"company_id": company_id}, {"$set": {"last_upgrade_invoice_id": None}},
        )
        logger.exception("subscription.upgrade.apply.failed invoice_id=%s sub_id=%s", invoice_id, sub_id)
        return

    await _notify_plan_changed(
        db, company_id, tier, cycle,
        (getattr(invoice, "amount_paid", 0) or 0) / 100,
        getattr(invoice, "currency", "usd") or "usd",
        scheduled=False, effective_at=None,
    )
    logger.info("subscription.upgrade.apply.done company_id=%s tier=%s invoice_id=%s", company_id, tier, invoice_id)


async def change_subscription_plan(
    db: AsyncIOMotorDatabase,
    company_id: str,
    tier: str,
    billing_cycle: str,
) -> dict:
    """
    Switch plan for a company that already has a Stripe subscription
    (including a free-tier one) — modifies the existing Subscription's
    price directly via the API instead of creating a new subscription or
    Checkout Session.

    Behavior depends on which way the price is moving (compared live
    against Stripe, not a hardcoded tier table — this also correctly
    handles monthly<->annual switches):
      - Still trialing: nothing's been charged yet, so ends the trial and
        switches immediately, full new price due now.
      - Upgrade (new price > current): switches the item immediately with
        no proration, then charges a flat one-off top-up of exactly
        (new_price - current_price) — the renewal date is left unchanged.
      - Downgrade (new price < current): no charge, no refund. A Stripe
        Subscription Schedule is created so the switch takes effect
        automatically at the renewal date already paid for.
      - Same price (e.g. relabeling onto an equivalent variant): plain
        immediate switch, billing_cycle_anchor reset to "now" — the
        original behavior, kept as the safe fallback.

    Uses payment_behavior="default_incomplete" (trial-end and same-price
    branches) so Stripe tells us explicitly what happened instead of us
    assuming a card is on file:
      - If the customer already has a usable default payment method,
        Stripe charges it immediately and the invoice is already "paid" —
        requires_payment comes back False, nothing more for the frontend
        to do.
      - If there's no payment method yet (e.g. upgrading straight from a
        card-less free trial), Stripe creates an invoice that needs
        confirmation — requires_payment comes back True with a
        client_secret, and the frontend shows the same Stripe Elements
        form used for brand-new signups.

    create_subscription_intent (below) is only for a company with no
    Stripe subscription at all yet.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY
    tier = _normalize_tier(tier)
    logger.info("subscription.change_plan.start company_id=%s tier=%s cycle=%s", company_id, tier, billing_cycle)

    price_key = f"{tier}:{billing_cycle}"
    price_id  = PRICE_MAP.get(price_key)
    if not price_id:
        logger.error("subscription.change_plan.invalid_plan key=%s", price_key)
        return {"error": "invalid_plan", "detail": f"Unknown plan: {price_key}"}

    existing = await db["subscriptions"].find_one({"company_id": company_id})
    if not existing or not existing.get("stripe_subscription_id"):
        # No Stripe subscription yet — create a fresh one instead of erroring
        logger.info("subscription.change_plan.no_existing_sub company_id=%s tier=%s, creating new", company_id, tier)
        return await create_subscription_intent(db, company_id, tier, billing_cycle)

    sub_id = existing["stripe_subscription_id"]
    try:
        sub = stripe.Subscription.retrieve(sub_id)

        if sub.status in ("incomplete", "incomplete_expired", "canceled"):
            # Can't modify these — start fresh with a new subscription instead.
            logger.warning(
                "subscription.change_plan.non_modifiable_sub_replacing company_id=%s old_sub_id=%s status=%s",
                company_id, sub_id, sub.status,
            )
            if sub.status != "canceled":
                try:
                    stripe.Subscription.cancel(sub_id)
                except stripe.StripeError as cancel_err:
                    logger.warning(
                        "subscription.change_plan.cancel_failed sub_id=%s error=%s",
                        sub_id, cancel_err,
                    )
            return await create_subscription_intent(db, company_id, tier, billing_cycle)

        item_id           = sub["items"]["data"][0]["id"]
        current_price_id  = sub["items"]["data"][0]["price"]["id"]
        base_metadata     = {"company_id": company_id, "tier": tier, "billing_cycle": billing_cycle}

        # Still trialing: nothing's been charged yet this period, so the
        # upgrade/downgrade split below doesn't apply — end the trial and
        # switch immediately, same as every plan change used to work.
        if sub.status == "trialing":
            updated = stripe.Subscription.modify(
                sub_id,
                items=[{"id": item_id, "price": price_id}],
                proration_behavior="none",
                payment_behavior="default_incomplete",
                trial_end="now",
                expand=["latest_invoice.confirmation_secret", "pending_setup_intent"],
                metadata=base_metadata,
            )
            client_secret, intent_kind, requires_payment = _extract_payment_confirmation(
                updated.latest_invoice, fallback_subscription=updated,
            )
            logger.info(
                "subscription.change_plan.ok(trial_end) company_id=%s tier=%s cycle=%s sub_id=%s "
                "requires_payment=%s intent_kind=%s",
                company_id, tier, billing_cycle, sub_id, requires_payment, intent_kind,
            )
            if not requires_payment:
                paid_invoice = updated.latest_invoice
                await _notify_plan_changed(
                    db, company_id, tier, billing_cycle,
                    (getattr(paid_invoice, "amount_paid", 0) or 0) / 100,
                    getattr(paid_invoice, "currency", "usd") or "usd",
                    scheduled=False, effective_at=None,
                )
            return {
                "ok": True,
                "requires_payment": requires_payment,
                "client_secret": client_secret if requires_payment else None,
                "intent_kind": intent_kind if requires_payment else None,
            }

        # Paying customer: compare current vs. target price to decide
        # upgrade (flat top-up, charged now, renewal date unchanged) vs.
        # downgrade (no charge, no refund, takes effect at the renewal
        # already paid for) vs. same price (plain immediate switch — e.g.
        # relabeling onto an equivalently-priced plan variant).
        current_amount = stripe.Price.retrieve(current_price_id).unit_amount or 0
        new_amount     = stripe.Price.retrieve(price_id).unit_amount or 0

        if new_amount > current_amount:
            # ── Upgrade: flat top-up — pay FIRST, switch plan after ─────────
            # The plan is only changed once the top-up invoice is actually
            # paid (immediately below if the saved card works, otherwise from
            # the invoice.payment_succeeded webhook). A declined or abandoned
            # payment therefore never leaves the customer on the higher plan.
            diff     = new_amount - current_amount
            customer = existing["stripe_customer_id"]
            currency = getattr(sub, "currency", "usd") or "usd"

            # Void any earlier upgrade invoice the customer never paid.
            await _void_open_upgrade_invoices(customer)

            # Standalone invoice (not linked to the subscription) so a failed
            # top-up can never push the subscription itself into past_due.
            invoice = stripe.Invoice.create(
                customer=customer,
                auto_advance=False,
                pending_invoice_items_behavior="exclude",
                metadata={
                    **base_metadata,
                    "kind":            "plan_upgrade",
                    "subscription_id": sub_id,
                    "price_id":        price_id,
                },
            )
            stripe.InvoiceItem.create(
                customer=customer,
                invoice=invoice.id,
                amount=diff,
                currency=currency,
                description=f"Upgrade to {tier.title()}",
            )
            invoice = stripe.Invoice.finalize_invoice(invoice.id)

            paid = False
            try:
                invoice = stripe.Invoice.pay(invoice.id, expand=["confirmation_secret"])
                paid = getattr(invoice, "status", None) == "paid"
            except stripe.StripeError as pay_err:
                logger.info(
                    "subscription.change_plan.upgrade_needs_confirmation company_id=%s error=%s",
                    company_id, pay_err,
                )

            if paid:
                await _apply_plan_upgrade(db, invoice)
                logger.info(
                    "subscription.change_plan.ok(upgrade) company_id=%s tier=%s cycle=%s sub_id=%s diff=%s paid=true",
                    company_id, tier, billing_cycle, sub_id, diff,
                )
                return {"ok": True, "requires_payment": False, "client_secret": None, "intent_kind": None}

            invoice = stripe.Invoice.retrieve(invoice.id, expand=["confirmation_secret"])
            client_secret, intent_kind, requires_payment = _extract_payment_confirmation(invoice)
            if not requires_payment:
                # Nothing to confirm and not paid — don't leave it dangling.
                try:
                    stripe.Invoice.void_invoice(invoice.id)
                except stripe.StripeError:
                    logger.warning("subscription.change_plan.upgrade_void_failed invoice_id=%s", invoice.id, exc_info=True)
                return {"error": "payment_failed", "detail": "Could not charge your card. Please add a payment method and try again."}

            logger.info(
                "subscription.change_plan.ok(upgrade) company_id=%s tier=%s cycle=%s sub_id=%s diff=%s "
                "requires_payment=true intent_kind=%s",
                company_id, tier, billing_cycle, sub_id, diff, intent_kind,
            )
            return {
                "ok": True,
                "requires_payment": True,
                "client_secret": client_secret,
                "intent_kind": intent_kind,
            }

        if new_amount < current_amount:
            # ── Downgrade: no charge now, switches at renewal ──────────────
            _, period_end = _period_bounds(sub)
            if not period_end:
                logger.error("subscription.change_plan.downgrade_no_period_end company_id=%s sub_id=%s", company_id, sub_id)
                return {"error": "no_period_end", "detail": "Could not determine renewal date."}
            period_end_ts = int(period_end.timestamp())

            schedule = stripe.SubscriptionSchedule.create(from_subscription=sub_id)
            phase0_start = schedule.phases[0]["start_date"]
            stripe.SubscriptionSchedule.modify(
                schedule.id,
                phases=[
                    {
                        "items": [{"price": current_price_id, "quantity": 1}],
                        "start_date": phase0_start,
                        "end_date": period_end_ts,
                        "proration_behavior": "none",
                        "metadata": {
                            "company_id": company_id,
                            "tier": existing.get("subscription_tier", ""),
                            "billing_cycle": existing.get("billing_cycle", "monthly"),
                        },
                    },
                    {
                        "items": [{"price": price_id, "quantity": 1}],
                        "start_date": period_end_ts,
                        "proration_behavior": "none",
                        "metadata": base_metadata,
                    },
                ],
            )
            await db["subscriptions"].update_one(
                {"company_id": company_id},
                {"$set": {
                    "pending_downgrade_tier":          tier,
                    "pending_downgrade_billing_cycle":  billing_cycle,
                    "pending_downgrade_effective_at":  period_end,
                    "stripe_schedule_id":              schedule.id,
                    "updated_at":                       datetime.now(timezone.utc),
                }},
            )
            logger.info(
                "subscription.change_plan.ok(downgrade_scheduled) company_id=%s tier=%s cycle=%s sub_id=%s "
                "schedule_id=%s effective_at=%s",
                company_id, tier, billing_cycle, sub_id, schedule.id, period_end,
            )
            await _notify_plan_changed(
                db, company_id, tier, billing_cycle, None,
                getattr(sub, "currency", "usd") or "usd",
                scheduled=True, effective_at=period_end,
            )
            return {"ok": True, "requires_payment": False, "client_secret": None, "intent_kind": None}

        # ── Same price — plain immediate switch, unchanged from before ─────
        updated = stripe.Subscription.modify(
            sub_id,
            items=[{"id": item_id, "price": price_id}],
            proration_behavior="none",
            payment_behavior="default_incomplete",
            billing_cycle_anchor="now",
            expand=["latest_invoice.confirmation_secret", "pending_setup_intent"],
            metadata=base_metadata,
        )
        client_secret, intent_kind, requires_payment = _extract_payment_confirmation(
            updated.latest_invoice, fallback_subscription=updated,
        )
        logger.info(
            "subscription.change_plan.ok(same_price) company_id=%s tier=%s cycle=%s sub_id=%s "
            "requires_payment=%s intent_kind=%s",
            company_id, tier, billing_cycle, sub_id, requires_payment, intent_kind,
        )
        if not requires_payment:
            paid_invoice = updated.latest_invoice
            await _notify_plan_changed(
                db, company_id, tier, billing_cycle,
                (getattr(paid_invoice, "amount_paid", 0) or 0) / 100,
                getattr(paid_invoice, "currency", "usd") or "usd",
                scheduled=False, effective_at=None,
            )
        # The customer.subscription.updated webhook will fire next and sync
        # the new tier/price/period into MongoDB — no manual write needed here
        # (except the downgrade branch above, which tracks the pending switch
        # itself since no webhook fires until the schedule's phase change).
        return {
            "ok": True,
            "requires_payment": requires_payment,
            "client_secret": client_secret if requires_payment else None,
            "intent_kind": intent_kind if requires_payment else None,
        }
    except stripe.StripeError as e:
        logger.error("subscription.change_plan.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def retry_payment(db: AsyncIOMotorDatabase, company_id: str) -> dict:
    """
    Powers the billing page's "Pay Now" button for a past_due/overdue
    subscription. Returns the open invoice's client_secret in the same
    {client_secret, intent_kind} shape change_subscription_plan already
    returns, so the frontend can reuse the exact same StripeElementsProvider
    + confirm flow — the PaymentElement lets the customer either reuse their
    saved card or enter a new one.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY

    existing = await db["subscriptions"].find_one({"company_id": company_id})
    if not existing or not existing.get("stripe_subscription_id"):
        return {"error": "no_subscription", "detail": "No subscription found."}

    sub_id = existing["stripe_subscription_id"]
    try:
        sub = stripe.Subscription.retrieve(
            sub_id, expand=["latest_invoice.confirmation_secret"],
        )
        latest_invoice = sub.latest_invoice
        invoice_status = getattr(latest_invoice, "status", None) if latest_invoice else None
        if not latest_invoice or invoice_status == "paid":
            logger.info("subscription.retry_payment.nothing_due company_id=%s sub_id=%s", company_id, sub_id)
            return {"ok": True, "requires_payment": False, "client_secret": None, "intent_kind": None}

        client_secret, intent_kind, _ = _extract_payment_confirmation(latest_invoice)
        if not client_secret:
            logger.warning(
                "subscription.retry_payment.no_client_secret company_id=%s sub_id=%s invoice_status=%s",
                company_id, sub_id, invoice_status,
            )
            return {"error": "no_open_invoice", "detail": "No payable invoice found."}

        logger.info(
            "subscription.retry_payment.ok company_id=%s sub_id=%s intent_kind=%s",
            company_id, sub_id, intent_kind,
        )
        return {
            "ok": True,
            "requires_payment": True,
            "client_secret": client_secret,
            "intent_kind": intent_kind,
        }
    except stripe.StripeError as e:
        logger.error("subscription.retry_payment.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


# How long a customer with automatic payments off has to pay each invoice
# before it's overdue (and the GRACE_PERIOD_DAYS clock starts on top of it).
MANUAL_INVOICE_DAYS_UNTIL_DUE = 7


async def set_auto_payment(db: AsyncIOMotorDatabase, company_id: str, enabled: bool) -> dict:
    """
    Backs the billing page's "Automatic Payments" toggle. On: Stripe charges
    the default card each billing period (charge_automatically). Off: Stripe
    emails an invoice each period instead, payable within
    MANUAL_INVOICE_DAYS_UNTIL_DUE days (send_invoice). The local doc is
    written straight away so the toggle reflects the change on the next read;
    the customer.subscription.updated webhook re-syncs it from Stripe anyway.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY
    existing = await db["subscriptions"].find_one({"company_id": company_id})
    if not existing or not existing.get("stripe_subscription_id"):
        return {"error": "no_subscription", "detail": "No subscription found."}

    sub_id = existing["stripe_subscription_id"]
    try:
        sub = stripe.Subscription.retrieve(sub_id)
        if getattr(sub, "status", None) in ("canceled", "incomplete_expired"):
            return {"error": "no_subscription", "detail": "No active subscription found."}

        if enabled:
            # Auto-pay with no card on file would just fail at renewal.
            has_card = bool(getattr(sub, "default_payment_method", None))
            if not has_card:
                customer = stripe.Customer.retrieve(sub.customer)
                has_card = bool(getattr(customer.invoice_settings, "default_payment_method", None))
            if not has_card:
                return {
                    "error": "no_payment_method",
                    "detail": "Add a card before turning on automatic payments.",
                }
            stripe.Subscription.modify(sub_id, collection_method="charge_automatically")
            collection_method = "charge_automatically"
        else:
            stripe.Subscription.modify(
                sub_id,
                collection_method="send_invoice",
                days_until_due=MANUAL_INVOICE_DAYS_UNTIL_DUE,
            )
            collection_method = "send_invoice"

        await db["subscriptions"].update_one(
            {"company_id": company_id},
            {"$set": {"collection_method": collection_method, "updated_at": datetime.now(timezone.utc)}},
        )
        logger.info(
            "subscription.auto_payment.set company_id=%s sub_id=%s collection_method=%s",
            company_id, sub_id, collection_method,
        )
        return {"ok": True, "collection_method": collection_method}
    except stripe.StripeError as e:
        logger.error("subscription.auto_payment.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def create_portal_session(
    db: AsyncIOMotorDatabase,
    company_id: str,
    return_url: str,
) -> dict:
    stripe.api_key = settings.STRIPE_SECRET_KEY
    sub_doc = await db["subscriptions"].find_one({"company_id": company_id})
    if not sub_doc or not sub_doc.get("stripe_customer_id"):
        logger.warning("subscription.portal.no_subscription company_id=%s", company_id)
        return {"error": "no_subscription", "detail": "No active subscription found."}
    try:
        session = stripe.billing_portal.Session.create(
            customer=sub_doc["stripe_customer_id"],
            return_url=return_url,
        )
        logger.info("subscription.portal.created company_id=%s", company_id)
        return {"portal_url": session.url}
    except stripe.StripeError as e:
        logger.error("subscription.portal.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def cancel_subscription(
    db: AsyncIOMotorDatabase,
    company_id: str,
    immediately: bool = False,
) -> dict:
    stripe.api_key = settings.STRIPE_SECRET_KEY
    sub_doc = await db["subscriptions"].find_one({"company_id": company_id})
    if not sub_doc or not sub_doc.get("stripe_subscription_id"):
        logger.warning("subscription.cancel.no_subscription company_id=%s", company_id)
        return {"error": "no_subscription", "detail": "No active subscription found."}
    sub_id = sub_doc["stripe_subscription_id"]
    try:
        if immediately:
            stripe.Subscription.cancel(sub_id)
        else:
            stripe.Subscription.modify(sub_id, cancel_at_period_end=True)
        logger.info("subscription.cancel.ok company_id=%s immediately=%s", company_id, immediately)

        # Sent synchronously here rather than relying on a webhook: an
        # immediate cancel does trigger customer.subscription.deleted (which
        # separately sends send_subscription_ended_email once Stripe gets to
        # it), but a soft cancel (immediately=False, the dashboard default)
        # fires no webhook that confirms this to the customer until right
        # before the period actually ends — leaving the action they just
        # took completely unacknowledged in the meantime.
        email, company_name = await _get_company_contact(db, company_id)
        if email:
            try:
                await send_cancellation_received_email(
                    email, company_name or "there", sub_doc.get("current_period_end"), immediately,
                )
            except Exception:
                logger.warning(
                    "subscription.cancel.email_failed company_id=%s", company_id, exc_info=True,
                )

        return {"ok": True}
    except stripe.StripeError as e:
        logger.error("subscription.cancel.stripe_error company_id=%s error=%s", company_id, e)
        return {"error": "stripe_error", "detail": str(e)}


async def get_subscription(
    db: AsyncIOMotorDatabase,
    company_id: str,
) -> dict | None:
    doc = await db["subscriptions"].find_one({"company_id": company_id}, {"_id": 0})
    if doc and await drop_stale_stripe_customer(db, company_id, doc.get("stripe_customer_id")):
        doc = await db["subscriptions"].find_one({"company_id": company_id}, {"_id": 0})
    logger.info("subscription.get company_id=%s found=%s", company_id, doc is not None)
    return doc


# ── Webhook dispatcher ────────────────────────────────────────────────────────

async def handle_webhook_event(db: AsyncIOMotorDatabase, event: Any) -> None:
    etype = event["type"]
    data  = event["data"]["object"]
    logger.info("webhook.dispatch type=%s event_id=%s", etype, getattr(event, "id", "?"))

    if etype == "checkout.session.completed":
        await _on_checkout_completed(db, data)
    elif etype in ("customer.subscription.created", "customer.subscription.updated"):
        await _on_subscription_upsert(db, data)
    elif etype == "customer.subscription.deleted":
        await _on_subscription_deleted(db, data)
    elif etype == "customer.subscription.trial_will_end":
        await _on_trial_will_end(db, data)
    elif etype == "invoice.payment_succeeded":
        await _on_payment_succeeded(db, data)
    elif etype == "invoice.payment_failed":
        await _on_payment_failed(db, data)
    else:
        logger.debug("webhook.ignored type=%s", etype)


# ── Event handlers ────────────────────────────────────────────────────────────

async def _on_checkout_completed(db: AsyncIOMotorDatabase, session: Any) -> None:
    session_id = getattr(session, "id", "?")
    metadata   = _read_metadata(session)
    logger.info("checkout.completed session_id=%s metadata=%s", session_id, metadata)

    company_id = metadata.get("company_id")
    if not company_id:
        logger.warning("checkout.completed.no_company_id session_id=%s", session_id)
        return

    sub_id = getattr(session, "subscription", None)
    if not sub_id:
        logger.warning("checkout.completed.no_sub_id session_id=%s company_id=%s", session_id, company_id)
        return

    tier          = _normalize_tier(metadata.get("tier", "professional"))
    billing_cycle = metadata.get("billing_cycle", "monthly")
    customer_id   = getattr(session, "customer", None)
    amount_total  = (getattr(session, "amount_total", 0) or 0) / 100
    currency      = getattr(session, "currency", "usd") or "usd"
    now           = datetime.now(timezone.utc)

    existing_doc  = await db["subscriptions"].find_one({"company_id": company_id}, {"subscription_tier": 1})
    existing_tier = _normalize_tier(existing_doc["subscription_tier"]) if existing_doc and existing_doc.get("subscription_tier") else None

    # Fetch the full subscription so period/trial dates are filled in right away
    # instead of waiting on a separate customer.subscription.* webhook.
    stripe.api_key = settings.STRIPE_SECRET_KEY
    try:
        sub = stripe.Subscription.retrieve(sub_id)
    except stripe.StripeError as e:
        logger.error("checkout.completed.subscription_retrieve_error sub_id=%s error=%s", sub_id, e)
        sub = None

    period_start, period_end = _period_bounds(sub) if sub else (None, None)
    trial_start  = _stripe_ts(getattr(sub, "trial_start", None)) if sub else None
    trial_end    = _stripe_ts(getattr(sub, "trial_end", None))   if sub else None
    sub_status   = getattr(sub, "status", "active") if sub else "active"

    logger.info("checkout.completed.writing company_id=%s tier=%s cycle=%s sub_id=%s customer_id=%s status=%s",
                company_id, tier, billing_cycle, sub_id, customer_id, sub_status)

    doc = {
        "company_id":             company_id,
        "stripe_customer_id":     customer_id,
        "stripe_subscription_id": sub_id,
        "subscription_tier":      tier,
        "billing_cycle":          billing_cycle,
        "payment_amount":         amount_total,
        "currency":               currency,
        "conversation_limit":     CONVERSATION_LIMITS.get(tier),
        "subscription_status":    sub_status,
        "cancel_at_period_end":   False,
        "current_period_start":   period_start,
        "current_period_end":     period_end,
        "trial_start":            trial_start,
        "trial_end":              trial_end,
        "updated_at":             now,
        # Set here so _on_subscription_upsert's own welcome-email logic
        # (which handles the custom Stripe-Elements signup flow — the one
        # actually used by this app's UI) sees it's already been sent for
        # this sub_id and doesn't send a second copy for the same signup.
        "welcome_email_sent_for_sub_id": sub_id,
    }
    _mark_free_trial_used(doc, existing_tier, tier)
    _apply_free_tier_trial(doc, tier)

    set_on_insert: dict[str, Any] = {"created_at": now, "conversations_used": 0}
    if "free_trial_used" not in doc:
        set_on_insert["free_trial_used"] = False

    result = await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": doc, "$setOnInsert": set_on_insert},
        upsert=True,
    )
    logger.info("checkout.completed.subscriptions_write matched=%s upserted_id=%s",
                result.matched_count, result.upserted_id)

    # A brand-new company doc is already at 0 via $setOnInsert above, but a
    # company re-subscribing after a cancellation would otherwise keep its
    # stale usage from before — always start a freshly-confirmed subscription
    # with a clean visitor count.
    await _reset_usage_for_company(db, company_id)

    await _sync_users_doc(db, company_id, sub_status, tier, period_end, period_start)

    # Best-effort — a failed confirmation email shouldn't fail the webhook
    # and trigger a Stripe retry that re-runs the whole handler.
    email, company_name = await _get_company_contact(db, company_id)
    if email:
        try:
            await send_subscription_confirmed_email(
                email, company_name or "there", tier, billing_cycle,
                amount_total, currency, period_end,
            )
        except Exception:
            logger.warning(
                "checkout.completed.confirmation_email_failed company_id=%s", company_id, exc_info=True,
            )

    logger.info("checkout.completed.done company_id=%s", company_id)


async def _on_subscription_upsert(db: AsyncIOMotorDatabase, sub: Any) -> None:
    sub_id   = getattr(sub, "id", "?")
    # Stripe does not deliver webhooks in order: a late "created" event can
    # arrive after the "updated" one that confirmed the card. Read the
    # subscription's current state instead of trusting the event's snapshot.
    stripe.api_key = settings.STRIPE_SECRET_KEY
    try:
        sub = stripe.Subscription.retrieve(sub_id)
    except stripe.StripeError as e:
        logger.warning("subscription.upsert.refetch_failed sub_id=%s error=%s — using event payload", sub_id, e)
    if getattr(sub, "status", None) in ("canceled", "incomplete_expired"):
        # Ended: customer.subscription.deleted handles that; a late
        # "updated" event must not undo what it did.
        logger.info("subscription.upsert.skipped_ended sub_id=%s status=%s", sub_id, sub.status)
        return
    metadata = _read_metadata(sub)
    logger.info("subscription.upsert sub_id=%s metadata=%s", sub_id, metadata)

    company_id = metadata.get("company_id")
    if not company_id:
        existing = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id})
        if existing:
            company_id = existing["company_id"]
            logger.info("subscription.upsert.fallback_lookup company_id=%s", company_id)
    if not company_id:
        logger.warning("subscription.upsert.no_company_id sub_id=%s", sub_id)
        return

    existing_doc  = await db["subscriptions"].find_one(
        {"company_id": company_id},
        {
            "subscription_tier": 1, "billing_cycle": 1, "cancel_at_period_end": 1,
            "pending_downgrade_tier": 1, "stripe_subscription_id": 1, "subscription_status": 1,
        },
    )
    if _is_stale_subscription_event(existing_doc, sub_id):
        logger.warning(
            "subscription.upsert.ignored_stale company_id=%s event_sub_id=%s stored_sub_id=%s",
            company_id, sub_id, existing_doc.get("stripe_subscription_id"),
        )
        return
    existing_tier = _normalize_tier(existing_doc["subscription_tier"]) if existing_doc and existing_doc.get("subscription_tier") else None
    tier          = _normalize_tier(metadata.get("tier") or (existing_doc.get("subscription_tier") if existing_doc else None))
    billing_cycle = metadata.get("billing_cycle") or (existing_doc.get("billing_cycle") if existing_doc else None) or "monthly"

    items_list = getattr(sub, "items", None)
    items_data = getattr(items_list, "data", []) if items_list else []
    price_obj  = getattr(items_data[0], "price", None) if items_data else None
    amount     = (getattr(price_obj, "unit_amount", 0) or 0) / 100
    currency   = getattr(price_obj, "currency", "usd") or "usd"

    logger.info("subscription.upsert.values company_id=%s tier=%s cycle=%s amount=%s status=%s",
                company_id, tier, billing_cycle, amount, getattr(sub, "status", "?"))

    now = datetime.now(timezone.utc)
    doc = _sub_doc_from_stripe(company_id, sub, tier, billing_cycle, amount, currency)
    doc["updated_at"] = now

    sub_status = getattr(sub, "status", "active")
    # Stripe marks a new trial "trialing" the moment it is created, before the
    # customer's card is confirmed (its pending_setup_intent stays open, and a
    # declined card leaves it open). Until the card is confirmed the company
    # has not subscribed: store it as "incomplete" so nothing treats it as a
    # live plan. customer.subscription.updated fires once the setup succeeds
    # (pending_setup_intent clears) and this handler then stores "trialing".
    effective_status = "incomplete" if _awaiting_card(sub) else sub_status
    doc["subscription_status"] = effective_status
    if effective_status == "trialing":
        # The trial is granted once per company, counted from when the card
        # is confirmed, so a declined card doesn't use it up.
        doc["free_trial_used"] = True

    _mark_free_trial_used(doc, existing_tier, tier)
    _apply_free_tier_trial(doc, tier)

    # A scheduled downgrade (change_subscription_plan's Subscription Schedule)
    # has just taken effect — the phase-2 metadata we set on it is what
    # produced this new `tier`. Clear the "pending" bookkeeping now that it's
    # no longer pending.
    if existing_doc and existing_doc.get("pending_downgrade_tier") == tier:
        doc["pending_downgrade_tier"] = None
        doc["pending_downgrade_billing_cycle"] = None
        doc["pending_downgrade_effective_at"] = None
        doc["stripe_schedule_id"] = None

    set_on_insert: dict[str, Any] = {"created_at": now, "conversations_used": 0}
    if "free_trial_used" not in doc:
        set_on_insert["free_trial_used"] = False

    result = await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": doc, "$setOnInsert": set_on_insert},
        upsert=True,
    )
    logger.info("subscription.upsert.db_write matched=%s upserted_id=%s", result.matched_count, result.upserted_id)

    # A genuine plan change (change_subscription_plan's upgrade/downgrade,
    # synced here rather than written directly there) gets a clean visitor
    # count immediately — don't make someone who just upgraded wait for next
    # month because they were already capped out on the old plan.
    if existing_tier and existing_tier != tier:
        await _reset_usage_for_company(db, company_id)

    # Nothing is paid or confirmed while incomplete, so leave the user's plan
    # as it was; it is updated once the payment or card setup succeeds.
    if effective_status != "incomplete":
        await _sync_users_doc(
            db, company_id, effective_status, tier,
            doc["current_period_end"], doc["current_period_start"],
        )

    # Auto-charged subscriptions start this clock in _on_payment_failed.
    if effective_status == "past_due" and doc["collection_method"] == "send_invoice":
        await _start_grace_period_if_needed(db, company_id)

    # Welcome/confirmation email — this is what actually fires for the real
    # signup flow (custom Stripe Elements, create_subscription_intent), unlike
    # send_subscription_confirmed_email's other call site in
    # _on_checkout_completed, which only fires for the legacy Stripe-hosted
    # Checkout path this app's UI doesn't use. Gated on effective_status so it
    # waits for the customer to actually confirm their card (not the raw
    # "incomplete" status the instant the Subscription object is created), and
    # claimed atomically on welcome_email_sent_for_sub_id so it fires exactly
    # once per real subscription — a later plan change keeps the same sub_id
    # and is correctly skipped, while a genuine resubscribe-after-cancel gets
    # a new sub_id and is correctly welcomed again.
    if effective_status in ("active", "trialing"):
        claimed_welcome = await db["subscriptions"].find_one_and_update(
            {"company_id": company_id, "welcome_email_sent_for_sub_id": {"$ne": sub_id}},
            {"$set": {"welcome_email_sent_for_sub_id": sub_id}},
        )
        if claimed_welcome:
            email, company_name = await _get_company_contact(db, company_id)
            if email:
                try:
                    await send_subscription_confirmed_email(
                        email, company_name or "there", tier, billing_cycle,
                        amount, currency, doc.get("current_period_end"),
                    )
                    logger.info("subscription.upsert.welcome_email_sent company_id=%s sub_id=%s", company_id, sub_id)
                except Exception:
                    logger.warning(
                        "subscription.upsert.welcome_email_failed company_id=%s", company_id, exc_info=True,
                    )

    # Notify only on the False→True transition so re-saving an already-ending
    # subscription doesn't spam a fresh alert on every webhook delivery.
    was_ending = bool(existing_doc.get("cancel_at_period_end")) if existing_doc else False
    now_ending = bool(doc.get("cancel_at_period_end"))
    if now_ending and not was_ending:
        await notification_service.create_subscription_ending_notification(
            db, company_id, doc.get("current_period_end"),
        )
    elif was_ending and not now_ending:
        # Customer un-canceled — clear the "ends tomorrow" flag so a future
        # cancellation gets its own fresh reminder email instead of being
        # silently skipped as "already sent".
        await db["subscriptions"].update_one(
            {"company_id": company_id},
            {"$set": {"ending_reminder_sent_at": None}},
        )

    logger.info("subscription.upsert.done company_id=%s", company_id)


async def _on_subscription_deleted(db: AsyncIOMotorDatabase, sub: Any) -> None:
    sub_id   = getattr(sub, "id", "?")
    metadata = _read_metadata(sub)
    logger.info("subscription.deleted sub_id=%s metadata=%s", sub_id, metadata)

    company_id = metadata.get("company_id")
    if not company_id:
        existing = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id})
        if existing:
            company_id = existing["company_id"]
    if not company_id:
        logger.warning("subscription.deleted.no_company_id sub_id=%s", sub_id)
        return

    current_doc = await db["subscriptions"].find_one(
        {"company_id": company_id},
        {"stripe_subscription_id": 1, "subscription_tier": 1, "subscription_status": 1},
    )
    if _is_stale_subscription_event(current_doc, sub_id):
        logger.warning(
            "subscription.deleted.ignored_stale company_id=%s event_sub_id=%s stored_sub_id=%s",
            company_id, sub_id, current_doc.get("stripe_subscription_id"),
        )
        return

    now = datetime.now(timezone.utc)
    if current_doc and current_doc.get("subscription_status") == "incomplete":
        # Never confirmed (e.g. a trial whose card was declined and never
        # retried): the company never had this plan, so there is no access to
        # take away and no "subscription ended" email to send.
        await db["subscriptions"].update_one(
            {"company_id": company_id},
            {"$set": {"subscription_status": "canceled", "updated_at": now}},
        )
        logger.info("subscription.deleted.never_confirmed company_id=%s sub_id=%s", company_id, sub_id)
        return

    await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": {
            "subscription_status": "canceled",
            "canceled_at":         _stripe_ts(getattr(sub, "canceled_at", None)) or now,
            "ended_at":            _stripe_ts(getattr(sub, "ended_at", None))    or now,
            "updated_at":          now,
        }},
    )
    user_oid = _to_object_id(company_id)
    await db["users"].update_one(
        {"_id": user_oid},
        {"$set": {
            # is_subscribed deliberately stays as-is: it only gates the
            # dashboard, and a company whose subscription ended (Stripe
            # cancels after its retries run out) must still reach the
            # dashboard/billing to pay and resume. The chatbot is what
            # actually stops, via chatbot_overdue below.
            "has_paid_subscription": False,
            "subscription_type":     "free",
            "subscription_end_date": now,
            # Subscription is gone (trial ended with no card, or cancelled
            # period ran out) — stop the chatbot answering visitors. The
            # dashboard/billing stay reachable so they can pay and resume.
            "chatbot_overdue":       True,
            "updated_at":            now,
        }},
    )
    invalidate_context(company_id)
    await notification_service.create_subscription_canceled_notification(db, company_id)

    # Best-effort — same reasoning as the confirmation email: don't let a
    # Resend hiccup turn into a Stripe webhook retry of the whole handler.
    email, company_name = await _get_company_contact(db, company_id)
    if email:
        try:
            await send_subscription_ended_email(email, company_name or "there")
        except Exception:
            logger.warning(
                "subscription.deleted.ended_email_failed company_id=%s", company_id, exc_info=True,
            )

    logger.info("subscription.deleted.done company_id=%s", company_id)


async def _on_payment_succeeded(db: AsyncIOMotorDatabase, invoice: Any) -> None:
    if _read_metadata(invoice).get("kind") == "plan_upgrade":
        # Standalone top-up invoice (see change_subscription_plan) — the only
        # thing to do is switch the plan now that it's paid.
        await _apply_plan_upgrade(db, invoice)
        return
    sub_id = _invoice_subscription_id(invoice)
    logger.info("payment.succeeded invoice_id=%s sub_id=%s", getattr(invoice, "id", "?"), sub_id)
    if not sub_id:
        return

    # A $0 invoice means nothing was paid: a trial's first invoice, or a plan
    # switch during a trial, is $0 and "paid" before any card is confirmed.
    # Never mark the company active or paid from one; its status comes from
    # the customer.subscription.* webhooks. Only a $0 renewal still starts a
    # new usage period.
    if (getattr(invoice, "amount_paid", 0) or 0) == 0:
        logger.info(
            "payment.succeeded.zero_amount invoice_id=%s sub_id=%s reason=%s",
            getattr(invoice, "id", "?"), sub_id, getattr(invoice, "billing_reason", None),
        )
        if getattr(invoice, "billing_reason", None) == "subscription_cycle":
            renewed = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id}, {"company_id": 1})
            if renewed:
                await _reset_usage_for_company(db, renewed["company_id"])
        return

    existing = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id})
    if not existing:
        logger.warning("payment.succeeded.no_subscription sub_id=%s — subscription doc missing", sub_id)
        return

    company_id   = existing["company_id"]
    start_ts, end_ts = _invoice_service_period(invoice)
    period_start = _stripe_ts(start_ts)
    period_end   = _stripe_ts(end_ts)
    now          = datetime.now(timezone.utc)

    was_past_due = existing.get("subscription_status") == "past_due"

    await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": {
            "subscription_status":    "active",
            "current_period_start":   period_start,
            "current_period_end":     period_end,
            "updated_at":             now,
            # Recovery — clear the whole grace-period episode.
            "past_due_since":         None,
            "hard_reminder_sent_at":  None,
            "is_overdue":             False,
        }},
    )
    tier = _normalize_tier(existing.get("subscription_tier"))
    await _sync_users_doc(db, company_id, "active", tier, period_end, period_start)

    if was_past_due:
        # Undo the chat-answering block immediately — don't make a recovered
        # customer wait out the 5-minute context cache.
        await db["users"].update_one(
            {"_id": _to_object_id(company_id)},
            {"$set": {"chatbot_overdue": False}},
        )
        invalidate_context(company_id)

        # The customer was told their chatbot would be (or has been) turned
        # off — confirm the payment landed and it's back on. Best-effort.
        email, company_name = await _get_company_contact(db, company_id)
        if email:
            try:
                await send_payment_received_email(
                    email,
                    company_name or "there",
                    (getattr(invoice, "amount_paid", 0) or 0) / 100,
                    getattr(invoice, "currency", None) or existing.get("currency") or "usd",
                )
                logger.info("payment.succeeded.recovery_email_sent company_id=%s", company_id)
            except Exception:
                logger.warning(
                    "payment.succeeded.recovery_email_failed company_id=%s", company_id, exc_info=True,
                )

    # New billing period (or the subscription's very first invoice, where
    # usage is already 0) — either way, a fresh period starts with a clean
    # visitor count.
    await _reset_usage_for_company(db, company_id)

    logger.info("payment.succeeded.done company_id=%s period_end=%s", company_id, period_end)


async def _on_trial_will_end(db: AsyncIOMotorDatabase, sub: Any) -> None:
    """Stripe fires this 3 days before a trial ends. Send a reminder notification."""
    sub_id   = getattr(sub, "id", "?")
    metadata = _read_metadata(sub)
    logger.info("trial_will_end sub_id=%s metadata=%s", sub_id, metadata)

    company_id = metadata.get("company_id")
    if not company_id:
        existing = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id})
        if existing:
            company_id = existing["company_id"]
    if not company_id:
        logger.warning("trial_will_end.no_company_id sub_id=%s", sub_id)
        return

    if _awaiting_card(sub):
        logger.info("trial_will_end.skipped_no_card company_id=%s sub_id=%s", company_id, sub_id)
        return

    trial_end = _stripe_ts(getattr(sub, "trial_end", None))
    await notification_service.create_trial_ending_notification(db, company_id, trial_end)
    logger.info("trial_will_end.done company_id=%s trial_end=%s", company_id, trial_end)


async def _on_payment_failed(db: AsyncIOMotorDatabase, invoice: Any) -> None:
    sub_id = _invoice_subscription_id(invoice)
    logger.info("payment.failed invoice_id=%s sub_id=%s", getattr(invoice, "id", "?"), sub_id)
    if not sub_id:
        return

    if getattr(invoice, "billing_reason", None) == "subscription_create":
        # The first payment of a new subscription was declined: the company
        # never subscribed, so there is no grace period or dunning to start.
        # The subscription stays incomplete and checkout can be retried.
        logger.info("payment.failed.first_payment_declined invoice_id=%s sub_id=%s", getattr(invoice, "id", "?"), sub_id)
        return

    existing = await db["subscriptions"].find_one({"stripe_subscription_id": sub_id})
    if not existing:
        logger.warning("payment.failed.no_subscription sub_id=%s", sub_id)
        return

    company_id = existing["company_id"]
    now        = datetime.now(timezone.utc)
    await db["subscriptions"].update_one(
        {"company_id": company_id},
        {"$set": {"subscription_status": "past_due", "updated_at": now}},
    )
    # Only start the grace-period clock on the FIRST failure of this
    # episode — a retry failing again a day later shouldn't push the
    # deadline back out.
    claimed_clock_start = await db["subscriptions"].find_one_and_update(
        {"company_id": company_id, "past_due_since": None},
        {"$set": {"past_due_since": now}},
    )
    tier = _normalize_tier(existing.get("subscription_tier"))
    await _sync_users_doc(db, company_id, "past_due", tier, existing.get("current_period_end"))
    await notification_service.create_payment_failed_notification(db, company_id)

    # Only email on the episode's first failure (claimed above) — Stripe
    # retries the same invoice multiple times before giving up, and each of
    # those shouldn't re-send the "payment due" email.
    if claimed_clock_start:
        await _send_payment_due_email_safe(db, company_id)

    logger.info("payment.failed.done company_id=%s", company_id)


async def _send_payment_due_email_safe(db: AsyncIOMotorDatabase, company_id: str) -> None:
    """Best-effort — same reasoning as every other lifecycle email here: don't
    let a Resend hiccup turn into a Stripe webhook retry of the whole handler."""
    email, company_name = await _get_company_contact(db, company_id)
    if not email:
        return
    try:
        await send_payment_due_email(email, company_name or "there")
    except Exception:
        logger.warning(
            "subscription.payment_due.email_failed company_id=%s", company_id, exc_info=True,
        )


async def _start_grace_period_if_needed(db: AsyncIOMotorDatabase, company_id: str) -> None:
    """With automatic payments off (collection_method=send_invoice) nothing is
    ever charged, so invoice.payment_failed never fires: an unpaid invoice that
    passes its due date only flips the subscription to past_due via
    customer.subscription.updated. Start the same grace-period episode
    _on_payment_failed would have, so the reminder / chatbot-off steps in
    process_overdue_subscriptions still apply. A no-op when the clock is
    already running (e.g. _on_payment_failed got there first)."""
    now = datetime.now(timezone.utc)
    claimed = await db["subscriptions"].find_one_and_update(
        {"company_id": company_id, "past_due_since": None},
        {"$set": {"past_due_since": now}},
    )
    if not claimed:
        return
    logger.info("subscription.grace_period.started company_id=%s", company_id)
    await notification_service.create_payment_failed_notification(db, company_id)
    await _send_payment_due_email_safe(db, company_id)


# ── Scheduled reminder: "ends tomorrow" email ────────────────────────────────
# Unlike every handler above, this isn't triggered by a Stripe webhook —
# Stripe only warns ahead of time for trials (trial_will_end, handled above),
# never for a plain cancel-at-period-end. A background loop (see main.py)
# calls this on an interval to catch subscriptions as they enter the
# reminder window.

async def send_ending_soon_reminders(db: AsyncIOMotorDatabase) -> None:
    """Emails every canceled-but-still-active subscription whose access ends
    within ENDING_SOON_REMINDER_WINDOW and hasn't been reminded yet.

    Claims each subscription with an atomic update (filtered on
    ending_reminder_sent_at being unset) before emailing it, so running this
    from multiple workers/instances — or on overlapping intervals — can
    never send the same reminder twice.
    """
    now = datetime.now(timezone.utc)
    window_end = now + ENDING_SOON_REMINDER_WINDOW

    cursor = db["subscriptions"].find({
        "cancel_at_period_end": True,
        "subscription_status": {"$in": ["active", "trialing"]},
        "current_period_end": {"$gte": now, "$lte": window_end},
        "ending_reminder_sent_at": None,
    })

    async for doc in cursor:
        company_id = doc["company_id"]

        claimed = await db["subscriptions"].find_one_and_update(
            {"_id": doc["_id"], "ending_reminder_sent_at": None},
            {"$set": {"ending_reminder_sent_at": now}},
        )
        if not claimed:
            continue  # another worker/run already claimed this one

        email, company_name = await _get_company_contact(db, company_id)
        if not email:
            logger.warning("subscription.ending_reminder.no_email company_id=%s", company_id)
            continue

        try:
            await send_subscription_ending_soon_email(
                email, company_name or "there", doc.get("current_period_end"),
            )
            logger.info("subscription.ending_reminder.sent company_id=%s", company_id)
        except Exception:
            logger.warning(
                "subscription.ending_reminder.send_failed company_id=%s", company_id, exc_info=True,
            )


# ── Scheduled job: grace-period dunning (day-3 reminder, day-7 cutoff) ────────
# Same reasoning as send_ending_soon_reminders above — this is polled by a
# background loop (see main.py), not triggered by a webhook, since neither
# "3 days into past_due" nor "7 days into past_due" is a Stripe event.

async def process_overdue_subscriptions(db: AsyncIOMotorDatabase) -> None:
    """Runs the two time-based steps of the grace-period state machine for
    every subscription currently past_due:

      - day HARD_REMINDER_AFTER_DAYS: send the escalated reminder email.
      - day GRACE_PERIOD_DAYS: flip is_overdue, turn the chatbot off, send
        the final "paused" email.

    Both steps use an atomic find_one_and_update claim (same pattern as
    send_ending_soon_reminders) so overlapping runs / multiple workers never
    double-send or double-flip.
    """
    now = datetime.now(timezone.utc)
    hard_reminder_cutoff = now - timedelta(days=HARD_REMINDER_AFTER_DAYS)
    overdue_cutoff        = now - timedelta(days=GRACE_PERIOD_DAYS)

    # ── Day-3 hard reminder ──────────────────────────────────────────────────
    cursor = db["subscriptions"].find({
        "subscription_status":    "past_due",
        "past_due_since":         {"$ne": None, "$lte": hard_reminder_cutoff},
        "hard_reminder_sent_at":  None,
    })
    async for doc in cursor:
        company_id = doc["company_id"]
        claimed = await db["subscriptions"].find_one_and_update(
            {"_id": doc["_id"], "hard_reminder_sent_at": None},
            {"$set": {"hard_reminder_sent_at": now}},
        )
        if not claimed:
            continue  # another worker/run already claimed this one

        email, company_name = await _get_company_contact(db, company_id)
        if not email:
            logger.warning("subscription.hard_reminder.no_email company_id=%s", company_id)
            continue
        try:
            await send_payment_hard_reminder_email(email, company_name or "there")
            logger.info("subscription.hard_reminder.sent company_id=%s", company_id)
        except Exception:
            logger.warning(
                "subscription.hard_reminder.send_failed company_id=%s", company_id, exc_info=True,
            )

    # ── Day-7 overdue cutoff — actually turns the chatbot off ───────────────
    cursor = db["subscriptions"].find({
        "subscription_status": "past_due",
        "past_due_since":      {"$ne": None, "$lte": overdue_cutoff},
        "is_overdue":          {"$ne": True},
    })
    async for doc in cursor:
        company_id = doc["company_id"]
        claimed = await db["subscriptions"].find_one_and_update(
            {"_id": doc["_id"], "is_overdue": {"$ne": True}},
            {"$set": {"is_overdue": True, "updated_at": now}},
        )
        if not claimed:
            continue  # another worker/run already claimed this one

        await db["users"].update_one(
            {"_id": _to_object_id(company_id)},
            {"$set": {"chatbot_overdue": True}},
        )
        invalidate_context(company_id)
        logger.info("subscription.overdue.chatbot_disabled company_id=%s", company_id)

        email, company_name = await _get_company_contact(db, company_id)
        if not email:
            logger.warning("subscription.overdue.no_email company_id=%s", company_id)
            continue
        try:
            await send_chatbot_overdue_email(email, company_name or "there")
            logger.info("subscription.overdue.email_sent company_id=%s", company_id)
        except Exception:
            logger.warning(
                "subscription.overdue.email_failed company_id=%s", company_id, exc_info=True,
            )
