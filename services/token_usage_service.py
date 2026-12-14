"""
services/token_usage_service.py
─────────────────────────────────
Counts the OpenAI tokens every company uses, and estimates what they cost.

How a call gets attributed to a company
  The code that starts work for a company (a chat reply, a training run, a
  lead summary) opens `usage_scope(company_id, feature)`. That sets a
  ContextVar, which asyncio copies into every task / thread started inside
  it, so the LLM callback and the embeddings wrapper in services/chatbot/llm.py
  can read it without company_id being passed down through every call.
  A call made outside any scope isn't attributed to anyone (and is logged).

How it's stored
  Recording only adds to an in-memory buffer; a background loop flushes it to
  the `token_usage` collection every FLUSH_INTERVAL_SECONDS as one `$inc`
  per company per day — so a chat reply never waits on an extra DB write.
  Anything still buffered is flushed on shutdown; a hard crash can lose up
  to one interval. Schema: model/token_usage_model.py.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from typing import Iterator, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from model.token_usage_model import USAGE_FEATURES, UsagePeriod

logger = logging.getLogger(__name__)

COLLECTION = "token_usage"
FLUSH_INTERVAL_SECONDS = 30

# USD per 1M tokens, OpenAI Standard tier (developers.openai.com/api/docs/pricing,
# checked 2026-12-14). Update here when OpenAI changes prices — usage already
# recorded keeps the cost it was priced at.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o-mini":            {"input": 0.15, "cached_input": 0.075, "output": 0.60},
    "gpt-4o":                 {"input": 2.50, "cached_input": 1.25,  "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "cached_input": 0.02,  "output": 0.0},
}


# ── Attribution scope ─────────────────────────────────────────────────────────

_scope: ContextVar[Optional[tuple[str, str]]] = ContextVar("token_usage_scope", default=None)


@contextmanager
def usage_scope(company_id: str | None, feature: str) -> Iterator[None]:
    """Attribute every OpenAI call made inside this block (including in tasks
    and threads it starts) to `company_id`, as `feature`."""
    token = _scope.set((company_id, feature) if company_id else None)
    try:
        yield
    finally:
        _scope.reset(token)


def current_scope() -> Optional[tuple[str, str]]:
    return _scope.get()


# ── Pricing ───────────────────────────────────────────────────────────────────

def _pricing_for(model: str | None) -> Optional[dict[str, float]]:
    if not model:
        return None
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    # OpenAI reports dated snapshots, e.g. "gpt-4o-mini-2024-07-18". Match the
    # longest known name it starts with, so "gpt-4o-mini-…" isn't priced as "gpt-4o".
    for name in sorted(MODEL_PRICING, key=len, reverse=True):
        if model.startswith(name):
            return MODEL_PRICING[name]
    return None


def estimate_cost(model: str | None, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> float:
    price = _pricing_for(model)
    if not price:
        return 0.0
    uncached = max(input_tokens - cached_input_tokens, 0)
    return (
        uncached * price["input"]
        + cached_input_tokens * price["cached_input"]
        + output_tokens * price["output"]
    ) / 1_000_000


# ── Recording (buffered) ──────────────────────────────────────────────────────

_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "requests", "cost_usd")

# (company_id, "YYYY-MM-DD", feature) -> counters. Written from the event loop
# and from worker threads (embeddings run in to_thread), hence the lock.
_buffer: dict[tuple[str, str, str], dict[str, float]] = {}
_lock = threading.Lock()
_unpriced_models_logged: set[str] = set()


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def record_usage(
    *,
    model: str | None,
    input_tokens: int,
    output_tokens: int = 0,
    cached_input_tokens: int = 0,
    feature: str | None = None,
) -> None:
    """Add one OpenAI call's usage to the current scope's company. `feature`
    overrides the scope's (used for embeddings). Never raises."""
    try:
        scope = _scope.get()
        if not scope:
            logger.debug("token_usage.unattributed model=%s input=%s output=%s", model, input_tokens, output_tokens)
            return
        company_id, scope_feature = scope
        feature = feature or scope_feature
        if feature not in USAGE_FEATURES:
            feature = "chat"

        if _pricing_for(model) is None and model and model not in _unpriced_models_logged:
            _unpriced_models_logged.add(model)
            logger.warning("token_usage.no_price model=%s — counted with cost 0; add it to MODEL_PRICING", model)

        cost = estimate_cost(model, input_tokens, cached_input_tokens, output_tokens)
        key = (company_id, _today(), feature)
        with _lock:
            row = _buffer.setdefault(key, dict.fromkeys(_FIELDS, 0))
            row["input_tokens"]        += input_tokens
            row["cached_input_tokens"] += cached_input_tokens
            row["output_tokens"]       += output_tokens
            row["requests"]            += 1
            row["cost_usd"]            += cost
    except Exception:
        logger.warning("token_usage.record_failed", exc_info=True)


async def flush(db: AsyncIOMotorDatabase) -> int:
    """Write everything buffered so far. Returns the number of rows written.
    A row that fails to write goes back into the buffer for the next flush."""
    with _lock:
        pending = dict(_buffer)
        _buffer.clear()
    if not pending:
        return 0

    now = datetime.now(timezone.utc)
    written = 0
    for (company_id, day, feature), row in pending.items():
        inc = {f"features.{feature}.{field}": row[field] for field in _FIELDS}
        inc["total_tokens"] = row["input_tokens"] + row["output_tokens"]
        inc["cost_usd"] = row["cost_usd"]
        try:
            await db[COLLECTION].update_one(
                {"company_id": company_id, "date": day},
                {"$inc": inc, "$set": {"updated_at": now}, "$setOnInsert": {"created_at": now}},
                upsert=True,
            )
            written += 1
        except Exception:
            logger.warning("token_usage.flush_failed company_id=%s date=%s", company_id, day, exc_info=True)
            with _lock:
                back = _buffer.setdefault((company_id, day, feature), dict.fromkeys(_FIELDS, 0))
                for field in _FIELDS:
                    back[field] += row[field]
    return written


async def flush_loop(get_db) -> None:
    while True:
        await asyncio.sleep(FLUSH_INTERVAL_SECONDS)
        try:
            await flush(get_db())
        except Exception:
            logger.exception("token_usage.flush_loop_failed")


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db[COLLECTION].create_index([("company_id", 1), ("date", 1)], unique=True)
    await db[COLLECTION].create_index("date")


# ── Reading (admin) ───────────────────────────────────────────────────────────

def period_start(period: UsagePeriod, today: date | None = None) -> Optional[str]:
    """First UTC day a period covers; None for 'all'. Weeks start on Monday."""
    today = today or datetime.now(timezone.utc).date()
    if period == "today":
        start = today
    elif period == "week":
        start = today - timedelta(days=today.weekday())
    elif period == "month":
        start = today.replace(day=1)
    elif period == "year":
        start = today.replace(month=1, day=1)
    else:
        return None
    return start.isoformat()


def _empty_totals() -> dict:
    return {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0,
            "total_tokens": 0, "requests": 0, "cost_usd": 0.0}


def _add_feature(totals: dict, usage: dict) -> None:
    for field in ("input_tokens", "cached_input_tokens", "output_tokens", "requests"):
        totals[field] += int(usage.get(field, 0) or 0)
    totals["total_tokens"] += int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
    totals["cost_usd"] += float(usage.get("cost_usd", 0) or 0)


def _round_cost(totals: dict) -> dict:
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    return totals


async def get_overview(db: AsyncIOMotorDatabase, period: UsagePeriod) -> dict:
    """Every company's total for one period, biggest spender first."""
    start = period_start(period)
    match = {"date": {"$gte": start}} if start else {}
    rows = await db[COLLECTION].aggregate([
        {"$match": match},
        {"$group": {
            "_id": "$company_id",
            "total_tokens": {"$sum": "$total_tokens"},
            "cost_usd": {"$sum": "$cost_usd"},
        }},
        {"$sort": {"cost_usd": -1}},
    ]).to_list(length=None)

    totals = _empty_totals()
    async for doc in db[COLLECTION].find(match, {"features": 1}):
        for usage in (doc.get("features") or {}).values():
            _add_feature(totals, usage)

    return {
        "period": period,
        "start_date": start,
        "totals": _round_cost(totals),
        "companies": [
            {"company_id": r["_id"], "total_tokens": int(r["total_tokens"]), "cost_usd": round(float(r["cost_usd"]), 6)}
            for r in rows
        ],
    }


async def get_company_usage(db: AsyncIOMotorDatabase, company_id: str) -> dict:
    """One company: totals + per-feature split for every period, the last 30
    days and the last 12 months (zero-filled so charts have no gaps)."""
    docs = await db[COLLECTION].find({"company_id": company_id}).sort("date", 1).to_list(length=None)

    today = datetime.now(timezone.utc).date()
    periods: dict[str, dict] = {}
    for period in ("today", "week", "month", "year", "all"):
        start = period_start(period, today)  # type: ignore[arg-type]
        totals = _empty_totals()
        by_feature = {f: _empty_totals() for f in USAGE_FEATURES}
        for doc in docs:
            if start and doc["date"] < start:
                continue
            for feature, usage in (doc.get("features") or {}).items():
                _add_feature(totals, usage)
                _add_feature(by_feature.setdefault(feature, _empty_totals()), usage)
        periods[period] = {
            "totals": _round_cost(totals),
            "by_feature": {f: _round_cost(t) for f, t in by_feature.items()},
        }

    by_day = {d["date"]: d for d in docs}
    daily = []
    for offset in range(29, -1, -1):
        day = (today - timedelta(days=offset)).isoformat()
        doc = by_day.get(day) or {}
        daily.append({
            "label": day,
            "total_tokens": int(doc.get("total_tokens", 0) or 0),
            "cost_usd": round(float(doc.get("cost_usd", 0) or 0), 6),
        })

    by_month: dict[str, list[float]] = {}
    for doc in docs:
        month = doc["date"][:7]
        agg = by_month.setdefault(month, [0, 0.0])
        agg[0] += int(doc.get("total_tokens", 0) or 0)
        agg[1] += float(doc.get("cost_usd", 0) or 0)
    monthly = []
    year, month = today.year, today.month
    labels = []
    for _ in range(12):
        labels.append(f"{year:04d}-{month:02d}")
        month -= 1
        if month == 0:
            year, month = year - 1, 12
    for label in reversed(labels):
        tokens, cost = by_month.get(label, [0, 0.0])
        monthly.append({"label": label, "total_tokens": int(tokens), "cost_usd": round(cost, 6)})

    return {
        "company_id": company_id,
        "periods": periods,
        "daily": daily,
        "monthly": monthly,
        "first_recorded": docs[0]["date"] if docs else None,
    }
