"""
routers/subscription_router.py
────────────────────────────────
Subscription endpoints.

  POST /subscription/checkout/{company_id}     — create Stripe Checkout session (legacy redirect flow)
  POST /subscription/create/{company_id}       — custom signup (Stripe Elements, no redirect)
  POST /subscription/change-plan/{company_id}  — switch plan directly (existing card on file)
  POST /subscription/retry-payment/{company_id} — get client_secret to pay an open invoice
  POST /subscription/auto-payment/{company_id} — turn automatic payments on/off
  POST /subscription/portal/{company_id}       — create Stripe billing portal session
  POST /subscription/cancel/{company_id}       — cancel subscription
  GET  /subscription/{company_id}              — get current subscription status
  POST /subscription/webhook                   — Stripe webhook receiver (raw body)
"""

from __future__ import annotations

import logging

import stripe
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel

from config import settings
from database import get_database
from routers.company_auth import require_company_access, require_company_owner
from model.subscription_model import GRACE_PERIOD_DAYS, SubscriptionResponse
from services.subscription.subscription_service import (
    cancel_subscription,
    change_subscription_plan,
    create_checkout_session,
    create_portal_session,
    create_subscription_intent,
    get_subscription,
    handle_webhook_event,
    retry_payment,
    set_auto_payment,
)

router = APIRouter(prefix="/subscription", tags=["Subscription"])
logger = logging.getLogger(__name__)


# ── Request / Response schemas ────────────────────────────────────────────────

class CheckoutRequest(BaseModel):
    # free | professional | advanced — "enterprise" is custom-priced and not
    # purchasable here; it always normalizes to "advanced" (see
    # subscription_service._LEGACY_TIER_ALIASES).
    tier:         str = "professional"
    billing_cycle: str = "monthly"       # monthly | annual
    success_url:  str
    cancel_url:   str


class CreateSubscriptionRequest(BaseModel):
    tier:          str = "professional"
    billing_cycle: str = "monthly"


class ChangePlanRequest(BaseModel):
    tier:          str = "professional"
    billing_cycle: str = "monthly"


class AutoPaymentRequest(BaseModel):
    enabled: bool


class PortalRequest(BaseModel):
    return_url: str


class CancelRequest(BaseModel):
    immediately: bool = False   # False = cancel at period end (keeps access)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _raise_service_error(result: dict) -> None:
    """Convert service-layer error dicts into HTTP exceptions."""
    err = result.get("error")
    if not err:
        return
    detail = result.get("detail", err)
    if err == "no_subscription":
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail)
    if err == "invalid_plan":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail)
    if err == "payment_failed":
        raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED, detail)
    if err == "already_subscribed":
        raise HTTPException(status.HTTP_409_CONFLICT, detail)
    if err == "no_payment_method":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail)
    raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail)


# ── POST /subscription/checkout/{company_id} ─────────────────────────────────

@router.post(
    "/checkout/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Create a Stripe Checkout session for the given plan",
)
async def checkout(
    company_id: str,
    payload: CheckoutRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await create_checkout_session(
        db=db,
        company_id=company_id,
        tier=payload.tier,
        billing_cycle=payload.billing_cycle,
        success_url=payload.success_url,
        cancel_url=payload.cancel_url,
    )
    _raise_service_error(result)
    return result   # {"checkout_url": "https://checkout.stripe.com/..."}


# ── POST /subscription/create/{company_id} ───────────────────────────────────

@router.post(
    "/create/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Start a custom signup — returns a PaymentIntent client_secret for Stripe Elements",
)
async def create_subscription(
    company_id: str,
    payload: CreateSubscriptionRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await create_subscription_intent(
        db=db,
        company_id=company_id,
        tier=payload.tier,
        billing_cycle=payload.billing_cycle,
    )
    _raise_service_error(result)
    return result   # {"subscription_id", "client_secret", "requires_payment", "intent_kind"}


# ── POST /subscription/change-plan/{company_id} ──────────────────────────────

@router.post(
    "/change-plan/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Switch plan directly using the saved payment method (no Checkout redirect)",
)
async def change_plan(
    company_id: str,
    payload: ChangePlanRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await change_subscription_plan(
        db=db,
        company_id=company_id,
        tier=payload.tier,
        billing_cycle=payload.billing_cycle,
    )
    _raise_service_error(result)
    return result   # {"ok", "requires_payment", "client_secret", "intent_kind"}


# ── POST /subscription/retry-payment/{company_id} ────────────────────────────

@router.post(
    "/retry-payment/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Get a client_secret to pay an open invoice (past_due 'Pay Now' button)",
)
async def retry_payment_route(
    company_id: str,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await retry_payment(db=db, company_id=company_id)
    _raise_service_error(result)
    return result   # {"ok", "requires_payment", "client_secret", "intent_kind"}


# ── POST /subscription/auto-payment/{company_id} ─────────────────────────────

@router.post(
    "/auto-payment/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Turn automatic payments on (charge the default card) or off (pay each invoice manually)",
)
async def auto_payment(
    company_id: str,
    payload: AutoPaymentRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await set_auto_payment(db=db, company_id=company_id, enabled=payload.enabled)
    _raise_service_error(result)
    return result   # {"ok", "collection_method"}


# ── POST /subscription/portal/{company_id} ───────────────────────────────────

@router.post(
    "/portal/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Create a Stripe Customer Portal session (manage plan / payment)",
)
async def portal(
    company_id: str,
    payload: PortalRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await create_portal_session(
        db=db,
        company_id=company_id,
        return_url=payload.return_url,
    )
    _raise_service_error(result)
    return result   # {"portal_url": "https://billing.stripe.com/..."}


# ── POST /subscription/cancel/{company_id} ───────────────────────────────────

@router.post(
    "/cancel/{company_id}",
    dependencies=[Depends(require_company_owner)],
    summary="Cancel the company's subscription (default: at period end)",
)
async def cancel(
    company_id: str,
    payload: CancelRequest = CancelRequest(),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await cancel_subscription(
        db=db,
        company_id=company_id,
        immediately=payload.immediately,
    )
    _raise_service_error(result)
    return {"ok": True, "message": "Subscription cancellation scheduled."}


# ── GET /subscription/{company_id} ───────────────────────────────────────────

@router.get(
    "/{company_id}",
    dependencies=[Depends(require_company_access)],
    summary="Get the current subscription status for a company",
)
async def get_status(
    company_id: str,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    doc = await get_subscription(db, company_id)
    # Use naive UTC for comparisons — MongoDB returns timezone-naive datetimes
    now = datetime.utcnow()
    now_aware = datetime.now(timezone.utc)

    if not doc:
        # No subscription record yet — return a default free-tier response
        # so the frontend always gets a valid object instead of a 404.
        return SubscriptionResponse(
            company_id=company_id,
            subscription_tier="free",
            subscription_status="active",
            billing_cycle="monthly",
            payment_amount=0.0,
            currency="usd",
            cancel_at_period_end=False,
            current_period_start=None,
            current_period_end=None,
            trial_end=None,
            is_active=True,
            is_in_trial=False,
            conversation_limit=1000,
            conversations_used=0,
            free_trial_used=False,
            past_due_since=None,
            grace_period_end=None,
            is_overdue=False,
            created_at=now_aware,
            updated_at=now_aware,
        )

    status_val = doc.get("subscription_status", "active")
    trial_end  = doc.get("trial_end")
    is_active  = status_val in ("active", "trialing")
    past_due_since = doc.get("past_due_since")
    grace_period_end = (
        past_due_since + timedelta(days=GRACE_PERIOD_DAYS) if past_due_since else None
    )
    # MongoDB stores naive UTC datetimes; strip tzinfo before comparing
    trial_end_naive = trial_end.replace(tzinfo=None) if trial_end and trial_end.tzinfo else trial_end
    is_in_trial = (
        status_val == "trialing"
        and trial_end_naive is not None
        and trial_end_naive > now
    )
    return SubscriptionResponse(
        company_id=doc["company_id"],
        subscription_tier=doc.get("subscription_tier", "free"),
        subscription_status=status_val,
        billing_cycle=doc.get("billing_cycle", "monthly"),
        payment_amount=doc.get("payment_amount", 0.0),
        currency=doc.get("currency", "usd"),
        cancel_at_period_end=doc.get("cancel_at_period_end", False),
        collection_method=doc.get("collection_method") or "charge_automatically",
        current_period_start=doc.get("current_period_start"),
        current_period_end=doc.get("current_period_end"),
        trial_end=trial_end,
        is_active=is_active,
        is_in_trial=is_in_trial,
        conversation_limit=doc.get("conversation_limit", 1000),
        conversations_used=doc.get("conversations_used", 0),
        free_trial_used=doc.get("free_trial_used", False),
        past_due_since=past_due_since,
        grace_period_end=grace_period_end,
        is_overdue=doc.get("is_overdue", False),
        pending_downgrade_tier=doc.get("pending_downgrade_tier"),
        pending_downgrade_effective_at=doc.get("pending_downgrade_effective_at"),
        created_at=doc.get("created_at", now),
        updated_at=doc.get("updated_at", now),
    )


# ── POST /subscription/webhook ────────────────────────────────────────────────
# IMPORTANT: This endpoint reads the RAW request body for Stripe signature
# verification. Do NOT add any body-parsing middleware before this route.

@router.post(
    "/webhook",
    summary="Stripe webhook receiver — verifies signature and dispatches events",
    include_in_schema=False,   # hide from public docs
)
async def stripe_webhook(
    request: Request,
    stripe_signature: str = Header(..., alias="stripe-signature"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    raw_body = await request.body()

    # Verify the webhook signature to ensure it came from Stripe
    try:
        event = stripe.Webhook.construct_event(
            payload=raw_body,
            sig_header=stripe_signature,
            secret=settings.STRIPE_WEBHOOK_SECRET,
        )
    except stripe.SignatureVerificationError as e:
        logger.warning("subscription.webhook.invalid_signature error=%s", e)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid Stripe signature.")
    except Exception as e:
        logger.error("subscription.webhook.parse_error error=%s", e)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Webhook parse error: {e}")

    # Dispatch to service layer — never raise from here (Stripe retries on non-2xx)
    try:
        await handle_webhook_event(db, event)
    except Exception as e:
        logger.exception(
            "subscription.webhook.handler_error event=%s error=%s",
            getattr(event, "type", "unknown"), e,
        )
        # Return 200 anyway so Stripe does not keep retrying a broken event
        return {"received": True, "warning": "Handler error — check server logs."}

    return {"received": True}
