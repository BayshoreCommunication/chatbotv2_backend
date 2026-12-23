import asyncio
import logging
from contextlib import asynccontextmanager

from database import close_mongo_connection, connect_to_mongo, get_database
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from jose import JWTError, jwt as jose_jwt

from config import settings
from utils.session_guard import session_revoked
from routers import (
    admin_route,
    appointments_router,
    apps_integration_router,
    auth_router,
    billing_router,
    chat_router,
    dashboard_router,
    invite_router,
    knowledge_router,
    lead_notification_router,
    lead_router,
    meta_webhook_router,
    notification_router,
    sales_lead_router,
    subscription_router,
    team_access_router,
    upload_router,
    user_profile_router,
    user_router,
    widget_settings,
)
from routers.chat_router import widget_router
from services.admin.admin_auth import seed_super_admin
from services.apps_integration import ensure_channel_connection_indexes
from services.lead_notification_service import ensure_indexes as ensure_lead_notification_indexes
from services import push_service, token_usage_service
from services.subscription.subscription_service import (
    process_overdue_subscriptions,
    send_ending_soon_reminders,
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
# Keep noisy third-party libs at WARNING so our own logs stand out
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("pinecone").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("watchfiles").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


# How often to check for canceled subscriptions entering their "ends
# tomorrow" reminder window. No Stripe webhook fires for this (unlike trial
# endings), so this is the only thing driving that email.
SUBSCRIPTION_REMINDER_INTERVAL_SECONDS = 60 * 60

# How often to check past_due subscriptions for the day-3 hard reminder and
# day-7 overdue cutoff. Neither is a Stripe webhook event, so this loop is
# what actually drives the grace-period clock.
OVERDUE_CHECK_INTERVAL_SECONDS = 60 * 60


async def _subscription_reminder_loop() -> None:
    while True:
        try:
            await send_ending_soon_reminders(get_database())
        except Exception:
            logger.exception("subscription_reminder_loop.failed")
        await asyncio.sleep(SUBSCRIPTION_REMINDER_INTERVAL_SECONDS)


async def _overdue_check_loop() -> None:
    while True:
        try:
            await process_overdue_subscriptions(get_database())
        except Exception:
            logger.exception("overdue_check_loop.failed")
        await asyncio.sleep(OVERDUE_CHECK_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await connect_to_mongo()
    await seed_super_admin(get_database())
    await ensure_channel_connection_indexes(get_database())
    await ensure_lead_notification_indexes(get_database())
    await token_usage_service.ensure_indexes(get_database())
    await push_service.ensure_indexes(get_database())
    reminder_task = asyncio.create_task(_subscription_reminder_loop())
    overdue_task  = asyncio.create_task(_overdue_check_loop())
    # Writes buffered per-company token counts to MongoDB every 30 s.
    usage_task    = asyncio.create_task(token_usage_service.flush_loop(get_database))
    yield
    reminder_task.cancel()
    overdue_task.cancel()
    usage_task.cancel()
    # Don't lose the last few seconds of token counts on a normal shutdown.
    try:
        await token_usage_service.flush(get_database())
    except Exception:
        logger.exception("token_usage.final_flush_failed")
    await close_mongo_connection()


app = FastAPI(
    title="AI Chatbot SaaS API",
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def reject_revoked_sessions(request: Request, call_next):
    """Turn away tokens whose access has since been taken away — a removed
    owner (ownership transferred) or a blocked/removed team member — on
    every endpoint at once. See utils/session_guard.py."""
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        try:
            claims = jose_jwt.decode(
                auth_header.split(" ", 1)[1].strip(),
                settings.SECRET_KEY,
                algorithms=[settings.ALGORITHM],
            )
        except JWTError:
            claims = None  # malformed/expired — the endpoint itself will reject it
        if claims and await session_revoked(get_database(), claims):
            return JSONResponse(
                status_code=401,
                content={"detail": "This session is no longer valid. Please sign in again."},
            )
    return await call_next(request)


# Added after the session guard so CORS stays the outermost layer and its
# headers are on the guard's 401 responses too.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(auth_router.router, prefix="/api/v1")
app.include_router(user_router.router, prefix="/api/v1")
app.include_router(chat_router.router, prefix="/api/v1")
app.include_router(knowledge_router.router, prefix="/api/v1")
app.include_router(appointments_router.router, prefix="/api")
app.include_router(user_profile_router.router, prefix="/api")
app.include_router(lead_router.router, prefix="/api/v1")
app.include_router(lead_notification_router.router, prefix="/api/v1")
app.include_router(sales_lead_router.router, prefix="/api/v1")
app.include_router(widget_settings.router, prefix="/api/v1")
app.include_router(upload_router.router, prefix="/api/v1")
app.include_router(widget_router, prefix="/api")
app.include_router(subscription_router.router, prefix="/api/v1")
app.include_router(billing_router.router, prefix="/api/v1")
app.include_router(dashboard_router.router, prefix="/api/v1")
app.include_router(notification_router.router, prefix="/api/v1")
app.include_router(admin_route.router, prefix="/api/v1")
app.include_router(invite_router.router, prefix="/api/v1")
app.include_router(team_access_router.router, prefix="/api/v1")
app.include_router(apps_integration_router.router, prefix="/api")
app.include_router(meta_webhook_router.router, prefix="/api")


@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "message": "AI Chatbot SaaS API is running 🚀"}


if __name__ == "__main__":
    import uvicorn

    # host="0.0.0.0" = accept connections from any device on the network
    # (phone, emulator, etc.), not just this machine
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
