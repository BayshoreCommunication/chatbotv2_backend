"""
model/token_usage_model.py
───────────────────────────
Pydantic models for OpenAI token usage, per company.

MongoDB collection: `token_usage`
──────────────────────────────────
One document per company per UTC day. Every OpenAI call made on a company's
behalf adds to that day's document (services/token_usage_service.py), split
by what the call was for. Weekly / monthly / yearly / all-time figures are
sums over these daily documents, never stored separately.

`cost_usd` is an ESTIMATE, priced when the usage is recorded (see
token_usage_service.MODEL_PRICING), so a later OpenAI price change doesn't
rewrite history.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

# What a call was for.
#   chat            — the chatbot answering a visitor (agent + its tool calls)
#   lead_extraction — pulling name / email / phone out of each visitor message
#   lead_summary    — summarising a long conversation for the Leads page
#   training        — building the knowledge base from a website
#   embeddings      — turning text into vectors (training + knowledge-base search)
UsageFeature = Literal["chat", "lead_extraction", "lead_summary", "training", "embeddings"]
USAGE_FEATURES: tuple[str, ...] = (
    "chat", "lead_extraction", "lead_summary", "training", "embeddings",
)

UsagePeriod = Literal["today", "week", "month", "year", "all"]


class FeatureUsage(BaseModel):
    input_tokens:        int   = 0
    cached_input_tokens: int   = Field(0, description="Part of input_tokens served from OpenAI's prompt cache (billed at a discount).")
    output_tokens:       int   = 0
    requests:            int   = 0
    cost_usd:            float = 0.0


class TokenUsageDayDoc(BaseModel):
    """Shape of one `token_usage` document."""
    company_id:   str
    date:         str = Field(..., description="UTC day, YYYY-MM-DD.")
    features:     dict[str, FeatureUsage] = Field(default_factory=dict)
    total_tokens: int   = 0
    cost_usd:     float = 0.0
    created_at:   Optional[datetime] = None
    updated_at:   Optional[datetime] = None


# ── Admin API responses ───────────────────────────────────────────────────────

class UsageTotals(BaseModel):
    input_tokens:        int   = 0
    cached_input_tokens: int   = 0
    output_tokens:       int   = 0
    total_tokens:        int   = 0
    requests:            int   = 0
    cost_usd:            float = 0.0


class CompanyUsageRow(BaseModel):
    company_id:   str
    total_tokens: int
    cost_usd:     float


class TokenUsageOverviewResponse(BaseModel):
    """GET /admin/token-usage — every company's usage for one period."""
    period:     UsagePeriod
    start_date: Optional[str] = Field(None, description="First UTC day counted (None for 'all').")
    totals:     UsageTotals
    companies:  list[CompanyUsageRow]


class PeriodUsage(BaseModel):
    totals:     UsageTotals
    by_feature: dict[str, UsageTotals]


class UsagePoint(BaseModel):
    label:        str = Field(..., description="YYYY-MM-DD for days, YYYY-MM for months.")
    total_tokens: int
    cost_usd:     float


class CompanyTokenUsageResponse(BaseModel):
    """GET /admin/token-usage/{company_id} — one company in detail."""
    company_id: str
    periods:    dict[str, PeriodUsage]   # keyed by UsagePeriod
    daily:      list[UsagePoint]         # last 30 days, oldest first, zero-filled
    monthly:    list[UsagePoint]         # last 12 months, oldest first, zero-filled
    first_recorded: Optional[str] = None
