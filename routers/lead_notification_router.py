"""
routers/lead_notification_router.py
─────────────────────────────────────
Lead Email Notifications — where new-lead emails go. The owner and every team
member (admin or not) can manage them; changing
anything needs a Professional or Advanced plan (reading doesn't, so the dashboard can show
an upgrade prompt).

  GET    /lead-notifications/{company_id}                          — settings
  POST  /lead-notifications/{company_id}/emails/invite     — add: email a confirmation link
  DELETE /lead-notifications/{company_id}/pending/{id}      — withdraw an unconfirmed invite
  POST   /lead-notifications/verify-link                    — the link was opened (no sign-in)
  DELETE /lead-notifications/{company_id}/emails/{entry_id} — remove one

There are no on/off switches: the account email and every confirmed address
always get lead emails (see lead_notification_service.get_recipients).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, EmailStr, Field

from database import get_database
from routers.company_auth import require_company_access
from services import lead_notification_service as svc

router = APIRouter(prefix="/lead-notifications", tags=["Lead Notifications"])


class InviteRequest(BaseModel):
    email: EmailStr


class VerifyLinkRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=200)


_ERROR_STATUS = {
    "not_found":         status.HTTP_404_NOT_FOUND,
    "already_exists":    status.HTTP_409_CONFLICT,
    "limit_reached":     status.HTTP_409_CONFLICT,
    "too_soon":          status.HTTP_429_TOO_MANY_REQUESTS,
    "invalid_token":     status.HTTP_404_NOT_FOUND,
    "link_expired":      status.HTTP_410_GONE,
    "email_send_failed": status.HTTP_502_BAD_GATEWAY,
}


def _raise(result: dict) -> None:
    err = result.get("error")
    if err:
        raise HTTPException(
            _ERROR_STATUS.get(err, status.HTTP_400_BAD_REQUEST), result.get("detail", err),
        )


async def require_extra_emails_plan(
    company_id: str = Depends(require_company_access),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> str:
    if not await svc.has_extra_emails_plan(db, company_id):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Extra lead emails are available on the Professional and Advanced plans.",
        )
    return company_id


@router.post("/verify-link")
async def verify_link(
    payload: VerifyLinkRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    """Public: the recipient opened the confirmation link from their email.
    The unguessable token is the proof — no sign-in needed."""
    result = await svc.confirm_link(db, payload.token)
    _raise(result)
    return result   # {"ok", "already_verified", "email", "company_name"}


@router.get("/{company_id}")
async def get_settings(
    company_id: str = Depends(require_company_access),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.get_settings(db, company_id)
    _raise(result)
    return result


@router.post("/{company_id}/emails/invite", status_code=status.HTTP_201_CREATED)
async def invite_email(
    payload: InviteRequest,
    company_id: str = Depends(require_extra_emails_plan),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.send_invite(db, company_id, payload.email)
    _raise(result)
    return result["pending"]   # {"id", "email", "expires_at", "sent_at"}


@router.delete("/{company_id}/pending/{pending_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_invite(
    pending_id: str,
    company_id: str = Depends(require_extra_emails_plan),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    _raise(await svc.cancel_invite(db, company_id, pending_id))


@router.delete("/{company_id}/emails/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_email(
    entry_id: str,
    company_id: str = Depends(require_extra_emails_plan),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    _raise(await svc.remove_email(db, company_id, entry_id))
