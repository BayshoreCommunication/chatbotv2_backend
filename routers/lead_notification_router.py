"""
routers/lead_notification_router.py
─────────────────────────────────────
Lead Email Notifications — where new-lead emails go. Owner only; changing
anything needs the Advanced plan (reading doesn't, so the dashboard can show
an upgrade prompt).

  GET    /lead-notifications/{company_id}                          — settings
  PATCH  /lead-notifications/{company_id}/owner                    — signup email on/off
  POST   /lead-notifications/{company_id}/emails/send-otp   — add, step 1: email a code
  POST   /lead-notifications/{company_id}/emails/verify     — add, step 2: right code saves it
  DELETE /lead-notifications/{company_id}/emails/{entry_id} — remove one
  PATCH  /lead-notifications/{company_id}/emails/{entry_id} — on/off
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, EmailStr, Field

from database import get_database
from routers.company_auth import require_company_owner
from services import lead_notification_service as svc

router = APIRouter(prefix="/lead-notifications", tags=["Lead Notifications"])


class EnabledRequest(BaseModel):
    enabled: bool


class SendOtpRequest(BaseModel):
    email: EmailStr


class VerifyRequest(BaseModel):
    email: EmailStr
    otp: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$")


_ERROR_STATUS = {
    "not_found":         status.HTTP_404_NOT_FOUND,
    "already_exists":    status.HTTP_409_CONFLICT,
    "limit_reached":     status.HTTP_409_CONFLICT,
    "too_soon":          status.HTTP_429_TOO_MANY_REQUESTS,
    "email_send_failed": status.HTTP_502_BAD_GATEWAY,
}


def _raise(result: dict) -> None:
    err = result.get("error")
    if err:
        raise HTTPException(
            _ERROR_STATUS.get(err, status.HTTP_400_BAD_REQUEST), result.get("detail", err),
        )


async def require_advanced_owner(
    company_id: str = Depends(require_company_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
) -> str:
    if not await svc.has_advanced_plan(db, company_id):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Lead email notifications are available on the Advanced plan.",
        )
    return company_id


@router.get("/{company_id}")
async def get_settings(
    company_id: str = Depends(require_company_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.get_settings(db, company_id)
    _raise(result)
    return result


@router.patch("/{company_id}/owner")
async def set_owner_enabled(
    payload: EnabledRequest,
    company_id: str = Depends(require_advanced_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    return await svc.set_owner_enabled(db, company_id, payload.enabled)


@router.post("/{company_id}/emails/send-otp")
async def send_otp(
    payload: SendOtpRequest,
    company_id: str = Depends(require_advanced_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.send_otp(db, company_id, payload.email)
    _raise(result)
    return result   # {"ok", "email", "expires_in_minutes"}


@router.post("/{company_id}/emails/verify", status_code=status.HTTP_201_CREATED)
async def verify_otp(
    payload: VerifyRequest,
    company_id: str = Depends(require_advanced_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.verify_otp(db, company_id, payload.email, payload.otp)
    _raise(result)
    return result["email"]


@router.delete("/{company_id}/emails/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_email(
    entry_id: str,
    company_id: str = Depends(require_advanced_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    _raise(await svc.remove_email(db, company_id, entry_id))


@router.patch("/{company_id}/emails/{entry_id}")
async def set_email_enabled(
    entry_id: str,
    payload: EnabledRequest,
    company_id: str = Depends(require_advanced_owner),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await svc.set_email_enabled(db, company_id, entry_id, payload.enabled)
    _raise(result)
    return result["email"]
