from __future__ import annotations

from typing import Any

from bson import ObjectId
from jose import JWTError, jwt
from fastapi import APIRouter, Depends, Header, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from config import settings
from database import get_database
from model.team_access_model import (
    AddMemberRequest,
    ChangeRoleRequest,
    TeamAccessResponse,
    ToggleStatusRequest,
    VerifyTokenRequest,
)
from services import team_access_service

router = APIRouter(prefix="/team-access", tags=["Team Access"])


# ── Auth helper ───────────────────────────────────────────────────────────────

def _extract_token(authorization: str | None) -> str:
    if not authorization:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    return authorization.split(" ", 1)[-1].strip()


async def _get_owner(
    db: AsyncIOMotorDatabase,
    authorization: str | None,
) -> tuple[dict[str, Any], str | None]:
    """Who may manage the team: the account owner, or an ACTIVE admin team
    member. Returns (owner user doc, the acting member's team_access id — None
    when the owner is acting).

    Plain team members hold a token for the owner's account too, so without
    this check they could invite more people or revoke the rest of the team.
    The admin role is read live from the database, never from the token."""
    token = _extract_token(authorization)
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")

    acting_member_id: str | None = None
    if payload.get("team_member"):
        role = await team_access_service.get_active_team_role(db, payload.get("team_access_id"))
        if role != "admin":
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "Only the account owner or an admin can manage team access",
            )
        acting_member_id = str(payload.get("team_access_id"))

    user_id = payload.get("sub")
    if not ObjectId.is_valid(user_id):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token")

    user = await db["users"].find_one({"_id": ObjectId(user_id), "is_active": True})
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found")
    return user, acting_member_id


def _not_self(member_id: str, acting_member_id: str | None) -> None:
    """An admin can't block, remove or re-role themselves — that's left to the
    owner or another admin, so nobody locks themselves out by accident."""
    if acting_member_id and member_id == acting_member_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "You can't change your own access. Ask the account owner or another admin.",
        )


def _raise(result: dict) -> None:
    err = result.get("error")
    if not err:
        return
    detail = result.get("detail", err)
    if err in ("not_found", "invalid_token"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail)
    if err in ("already_exists", "limit_reached"):
        raise HTTPException(status.HTTP_409_CONFLICT, detail)
    if err == "forbidden":
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail)
    if err == "email_in_use":
        raise HTTPException(status.HTTP_409_CONFLICT, detail)
    raise HTTPException(status.HTTP_400_BAD_REQUEST, detail)


# ── POST /api/v1/team-access  — owner/admin adds a member ──────────────────────────

@router.post("", status_code=status.HTTP_201_CREATED, response_model=TeamAccessResponse)
async def add_member(
    payload: AddMemberRequest,
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, _ = await _get_owner(db, authorization)
    result = await team_access_service.add_team_member(
        db, owner["_id"], payload.name, payload.email, payload.role
    )
    _raise(result)
    return result["member"]


# ── GET /api/v1/team-access  — owner/admin lists members ───────────────────────────

@router.get("", response_model=list[TeamAccessResponse])
async def list_members(
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, _ = await _get_owner(db, authorization)
    members  = await team_access_service.list_team_members(db, owner["_id"])
    return members


# ── GET /api/v1/team-access/owner  — who owns this account ──────────────────

@router.get("/owner")
async def get_owner(
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, _ = await _get_owner(db, authorization)
    result = await team_access_service.get_owner_summary(db, owner["_id"])
    _raise(result)
    return result


# ── POST /api/v1/team-access/remove-owner  — admin removes the owner ───────

@router.post("/remove-owner")
async def remove_owner(
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    """The owner counts as an admin, and any admin can remove them. The first
    admin in the team list becomes the new owner."""
    owner, acting = await _get_owner(db, authorization)
    if not acting:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You can't remove yourself as the owner.")
    result = await team_access_service.remove_owner(db, owner["_id"], acting)
    _raise(result)
    # If the acting admin is the new owner, their team session has ended
    # (their team record is gone) — they sign in again with their own email.
    return {
        "ok": True,
        "new_owner_email": result["new_owner_email"],
        "you_are_new_owner": result["you_are_new_owner"],
    }


# ── POST /api/v1/team-access/verify  — member clicks email link (no auth) ────

@router.post("/verify")
async def verify_member(
    payload: VerifyTokenRequest,
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    result = await team_access_service.verify_team_member(db, payload.token)
    _raise(result)
    return result


# ── PATCH /api/v1/team-access/{member_id}/toggle  — block / unblock ──────────

@router.patch("/{member_id}/toggle")
async def toggle_member(
    member_id: str,
    payload: ToggleStatusRequest,
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, acting = await _get_owner(db, authorization)
    _not_self(member_id, acting)
    result = await team_access_service.toggle_member_status(
        db, owner["_id"], member_id, payload.status
    )
    _raise(result)
    return {"ok": True}


# ── PATCH /api/v1/team-access/{member_id}/role  — admin ↔ member ────────────

@router.patch("/{member_id}/role")
async def change_member_role(
    member_id: str,
    payload: ChangeRoleRequest,
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, acting = await _get_owner(db, authorization)
    _not_self(member_id, acting)
    result = await team_access_service.change_member_role(
        db, owner["_id"], member_id, payload.role
    )
    _raise(result)
    return {"ok": True}


# ── DELETE /api/v1/team-access/{member_id}  — revoke access ──────────────────

@router.delete("/{member_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_member(
    member_id: str,
    authorization: str | None = Header(default=None, alias="Authorization"),
    db: AsyncIOMotorDatabase = Depends(get_database),
):
    owner, acting = await _get_owner(db, authorization)
    _not_self(member_id, acting)
    result = await team_access_service.revoke_member(db, owner["_id"], member_id)
    _raise(result)
