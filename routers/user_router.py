from typing import Any

from bson import ObjectId
from fastapi import APIRouter, HTTPException, status, Depends, Query, Header
from jose import JWTError, jwt
from motor.motor_asyncio import AsyncIOMotorDatabase

from config import settings
from database import get_database
from schemas.user import UserCreate, UserUpdate, UserResponse, UserListResponse
from services import user_service
from services.admin.admin_auth import get_current_admin

router = APIRouter(prefix="/users", tags=["Users"])


async def _admin_or_self(
    user_id: str,
    db: AsyncIOMotorDatabase = Depends(get_database),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any]:
    """Allow an active admin, or the company itself (owner or team member token)."""
    token = (authorization or "").strip()
    if token.lower().startswith("bearer "):
        token = token.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")

    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    sub = payload.get("sub")
    if not isinstance(sub, str) or not ObjectId.is_valid(sub):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")

    if sub == user_id:
        return {"id": sub, "kind": "self"}

    if await db["admins"].find_one({"_id": ObjectId(sub), "is_active": True}, {"_id": 1}):
        return {"id": sub, "kind": "admin"}

    raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Not allowed to access this user.")


@router.post("/", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def create_user(
    payload: UserCreate,
    db: AsyncIOMotorDatabase = Depends(get_database),
    _admin: dict = Depends(get_current_admin),
):
    user = await user_service.create_user(db, payload)
    if user is None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=f"Email '{payload.email}' is already registered.")
    return user


@router.get("/", response_model=UserListResponse)
async def list_users(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    db: AsyncIOMotorDatabase = Depends(get_database),
    _admin: dict = Depends(get_current_admin),
):
    return await user_service.get_all_users(db, page=page, page_size=page_size)


@router.get("/{user_id}", response_model=UserResponse)
async def get_user(
    user_id: str,
    db: AsyncIOMotorDatabase = Depends(get_database),
    _caller: dict = Depends(_admin_or_self),
):
    user = await user_service.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
    return user


@router.patch("/{user_id}", response_model=UserResponse)
async def update_user(
    user_id: str,
    payload: UserUpdate,
    db: AsyncIOMotorDatabase = Depends(get_database),
    _admin: dict = Depends(get_current_admin),
):
    user = await user_service.update_user(db, user_id, payload)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
    return user


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: str,
    db: AsyncIOMotorDatabase = Depends(get_database),
    _admin: dict = Depends(get_current_admin),
):
    if not await user_service.delete_user(db, user_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
