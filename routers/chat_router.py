"""
routers/chat_router.py
───────────────────────
Thin FastAPI router — only HTTP endpoint logic lives here.
All AI logic (LLM, tools, agent, prompts) lives in services/chatbot/.

Endpoints:
  POST /chat/{company_id}         — send a message, get an AI reply
  GET  /chat/{company_id}/status  — agent + tool health for this company
"""

from __future__ import annotations
import asyncio
import logging
import time
from datetime import datetime, timezone

from bson import ObjectId
from fastapi import APIRouter, Depends, Header, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from jose import JWTError, jwt
from pydantic import BaseModel
from pymongo import ReturnDocument

from config import settings
from database import get_database
from services import lead_service, notification_service
from services.chatbot import (
    build_company_agent,
    get_cached_tool_names,
    register_thread_activity,
)
from services.chatbot.company_context import get_company_context
from services.chatbot.lead_extractor import LeadInfo, extract_lead_info_async
from services.chatbot.session_cache import (
    create_or_refresh_session,
    get_session,
    update_session_lead,
)
from services.chatbot.tools import build_tools
from services.chatbot.live_chat import (
    is_human_takeover,
    notify_ai_reply,
    notify_ai_typing,
    notify_visitor_message,
    save_visitor_message,
)
from services.chatbot.ws_manager import ws_manager
from model.apps_integration_model import ChannelType
from services.apps_integration import MetaSendError, send_owner_reply_to_channel
from services.subscription.subscription_service import check_and_count_visitor
from services.token_usage_service import usage_scope
from utils.session_guard import session_revoked

router = APIRouter(prefix="/chat", tags=["Chat"])
widget_router = APIRouter(prefix="/chatbot", tags=["Widget Chat"])
logger = logging.getLogger(__name__)

# Holds references to fire-and-forget tasks so they aren't garbage-collected mid-run.
_background_tasks: set[asyncio.Task] = set()

# Shown to end visitors for ANY failure that isn't their fault — billing
# overdue, usage cap hit, or a genuine technical failure (LLM provider error,
# unexpected exception, etc.). Never leak internal error text (provider
# error codes, stack traces, quota messages) to the widget — visitors don't
# need or want that, and it can expose implementation details.
TECHNICAL_ISSUE_REPLY = "We're facing some technical issues right now — please try again a bit later."

# Short acknowledgements that can never contain contact info — skip LLM extraction.
_SKIP_EXTRACTION_WORDS = frozenset({
    "yes", "no", "okay", "ok", "sure", "hi", "hello",
    "thanks", "thank you", "confirmed", "yesterday", "today",
    "nope", "yep", "yup", "great", "perfect", "alright", "fine",
})


async def _require_dashboard_auth(
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str:
    """Verify JWT and return the authenticated user's company_id."""
    if not authorization:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    token = authorization.strip()
    if token.lower().startswith("bearer "):
        token = token.split(" ", 1)[1].strip()
    return await _company_id_from_token(token)


async def _company_id_from_token(token: str) -> str:
    """Shared by the HTTP endpoints above and the dashboard websocket, which
    can't send an Authorization header and passes the token as ?token=."""
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    user_id = payload.get("sub")
    if not isinstance(user_id, str) or not ObjectId.is_valid(user_id):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")
    db = get_database()
    user = await db["users"].find_one({"_id": ObjectId(user_id), "is_active": True})
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    # The websocket passes its token as ?token=, so the HTTP session guard in
    # main.py never sees it — apply the same check here.
    if await session_revoked(db, payload):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Session is no longer valid")
    return str(user["_id"])


# ── WebSocket: dashboard owner ────────────────────────────────────────────────

@router.websocket("/{company_id}/ws")
async def dashboard_ws(
    company_id: str,
    websocket: WebSocket,
    token: str = Query(default=""),
):
    # Every live visitor message for this company flows through this socket,
    # and company_id is public (it's in the widget's API key) — so only a
    # signed-in owner/team member of this company may listen.
    try:
        auth_company_id = await _company_id_from_token(token)
    except HTTPException:
        auth_company_id = None
    if auth_company_id != company_id:
        await websocket.close(code=4401)
        return

    await ws_manager.connect_dashboard(company_id, websocket)
    try:
        while True:
            await websocket.receive_text()  # keep-alive pings
    except WebSocketDisconnect:
        ws_manager.disconnect_dashboard(company_id, websocket)


# ── WebSocket: widget visitor ─────────────────────────────────────────────────

@widget_router.websocket("/ws")
async def widget_ws(
    websocket: WebSocket,
    api_key: str = Query(..., alias="apiKey"),
    session_id: str = Query(default="default", alias="sessionId"),
):
    company_id = api_key[4:] if api_key.startswith("org-") else api_key
    if not ObjectId.is_valid(company_id):
        await websocket.close(code=4001)
        return

    session_key = f"{company_id}:{session_id}"
    await ws_manager.connect_widget(session_key, websocket)
    try:
        while True:
            await websocket.receive_text()  # keep-alive pings from widget
    except WebSocketDisconnect:
        ws_manager.disconnect_widget(session_key, websocket)


# ── Takeover: toggle ──────────────────────────────────────────────────────────

class TakeoverRequest(BaseModel):
    active: bool


@router.patch("/{company_id}/{session_id}/takeover")
async def toggle_takeover(
    company_id: str,
    session_id: str,
    payload: TakeoverRequest,
    auth_company_id: str = Depends(_require_dashboard_auth),
):
    if auth_company_id != company_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied.")
    db = get_database()
    now = datetime.now(timezone.utc)

    # Only one conversation per company can be taken over at a time: taking
    # over a new one hands every other one back to the AI. updated_at is left
    # alone on those so releasing them doesn't reshuffle the chat list.
    released: list[str] = []
    if payload.active:
        released = [
            str(doc["session_id"])
            async for doc in db["chat_sessions"].find(
                {"company_id": company_id, "human_takeover": True, "session_id": {"$ne": session_id}},
                {"session_id": 1},
            )
        ]
        if released:
            await db["chat_sessions"].update_many(
                {"company_id": company_id, "session_id": {"$in": released}},
                {"$set": {"human_takeover": False}},
            )

    await db["chat_sessions"].update_one(
        {"company_id": company_id, "session_id": session_id},
        {"$set": {"human_takeover": payload.active, "updated_at": now}},
        upsert=True,
    )

    for changed_session_id, active in [(session_id, payload.active)] + [(s, False) for s in released]:
        await ws_manager.push_to_widget(f"{company_id}:{changed_session_id}", {
            "type": "takeover_status",
            "active": active,
        })
        # Keeps every open dashboard tab (and team member) in sync.
        await ws_manager.notify_dashboard(company_id, {
            "type": "takeover_changed",
            "session_id": changed_session_id,
            "active": active,
        })
    return {"ok": True, "human_takeover": payload.active, "released_session_ids": released}


# ── Owner reply ───────────────────────────────────────────────────────────────

class OwnerReplyRequest(BaseModel):
    content: str


@router.post("/{company_id}/{session_id}/owner-reply")
async def owner_reply(
    company_id: str,
    session_id: str,
    payload: OwnerReplyRequest,
    auth_company_id: str = Depends(_require_dashboard_auth),
):
    if auth_company_id != company_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied.")
    if not payload.content.strip():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Reply cannot be empty.")
    db = get_database()

    # Messenger / Instagram / WhatsApp conversations: deliver through Meta
    # first, and only save the reply once Meta has accepted it, so the
    # dashboard never shows a message the customer didn't get. Widget
    # conversations (no channel stored) are delivered over the widget
    # websocket below.
    session_doc = await db["chat_sessions"].find_one(
        {"company_id": company_id, "session_id": session_id},
        {"channel": 1, "channel_external_id": 1},
    ) or {}
    channel = session_doc.get("channel")
    if channel in {c.value for c in ChannelType}:
        try:
            await send_owner_reply_to_channel(
                db, company_id, ChannelType(channel), str(session_doc.get("channel_external_id") or ""),
                session_id, payload.content.strip(),
            )
        except MetaSendError as exc:
            logger.warning(
                "chat.owner_reply.channel_send_failed company_id=%s session_id=%s channel=%s error=%s",
                company_id, session_id, channel, exc,
            )
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=str(exc))

    now = datetime.now(timezone.utc)
    msg = {
        "role": "assistant",
        "content": payload.content.strip(),
        "timestamp": now,
        "source": "human",
    }
    await db["chat_sessions"].update_one(
        {"company_id": company_id, "session_id": session_id},
        {"$push": {"messages": msg}, "$set": {"updated_at": now}},
    )
    session_key = f"{company_id}:{session_id}"
    await ws_manager.push_to_widget(session_key, {
        "type": "owner_reply",
        "content": payload.content.strip(),
        "timestamp": now.isoformat(),
    })
    return {"ok": True, "timestamp": now.isoformat()}


# ── Schemas ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = "default"
    visitor_id: str | None = None
    message: str
    user_timezone: str | None = None
    # Which channel this message came in on — "widget" (default, the public
    # website chat) or "messenger"/"instagram"/"whatsapp" (set by
    # services.apps_integration's get_ai_reply, which posts here too). Used
    # only to scope the visitor-limit counter per channel.
    channel: str = "widget"


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    company_id: str
    tools_used: list[str] = []


class StatusResponse(BaseModel):
    company_id: str
    company_name: str
    company_type: str
    is_trained: bool
    entries_stored: int
    quality_score: float
    categories: list[str]
    tools_available: list[str]
    agent_cached: bool


class HistoryMessage(BaseModel):
    role: str
    content: str
    timestamp: datetime | None = None
    source: str | None = None


class ConversationHistoryItem(BaseModel):
    session_id: str
    exchange_count: int
    lead_captured: bool
    lead_name: str | None = None
    lead_phone: str | None = None
    lead_email: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    tools_used_history: list[list[str]]
    messages: list[HistoryMessage]
    # "messenger" / "instagram" / "whatsapp"; None for website-widget chats.
    channel: str | None = None
    human_takeover: bool = False


class ConversationHistoryResponse(BaseModel):
    company_id: str
    total_sessions: int
    limit: int
    offset: int
    sessions: list[ConversationHistoryItem]


# ── POST /chat/{company_id} ───────────────────────────────────────────────────

@router.post(
    "/{company_id}",
    response_model=ChatResponse,
    summary="Chat with company AI",
)
async def chat(company_id: str, payload: ChatRequest):
    """
    Send a message to the AI assistant for a specific company.

    - `company_id` — MongoDB ObjectId of the company (from signup).
    - `session_id` — any string; same ID preserves conversation memory.
    - `message`    — the visitor's question or message.

    The agent uses the company's trained Pinecone knowledge base (if trained),
    DuckDuckGo web search, and Wikipedia as fallbacks.
    """
    # Every OpenAI call this reply makes (agent, tools, knowledge-base search)
    # is counted against this company — see services/token_usage_service.py.
    with usage_scope(company_id, "chat"):
        return await _chat(company_id, payload)


async def _chat(company_id: str, payload: ChatRequest) -> ChatResponse:
    t_start = time.monotonic()

    # ── Validate message ──────────────────────────────────────────────────────
    if not payload.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty.",
        )
    if len(payload.message) > 2000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message too long (max 2000 characters).",
        )

    logger.info(
        "chat.request.in company_id=%s session_id=%s message_len=%d user_timezone=%r",
        company_id, payload.session_id, len(payload.message), payload.user_timezone,
    )

    # ── Load company context ──────────────────────────────────────────────────
    t_ctx = time.monotonic()
    ctx = await get_company_context(company_id)
    if ctx is None:
        logger.warning(
            "chat.request.rejected company_id=%s reason=company_not_found",
            company_id,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Company not found.",
        )

    elapsed_ctx = int((time.monotonic() - t_ctx) * 1000)
    logger.info(
        "chat.context.loaded company_id=%s company_name=%r is_trained=%s "
        "entries_stored=%d elapsed_ms=%d",
        company_id, ctx["company_name"], ctx["is_trained"],
        ctx["entries_stored"], elapsed_ctx,
    )

    # ── Billing gate — subscription overdue past its grace period ───────────
    # Checked before the visitor-limit gate below since non-payment is a more
    # fundamental block than a usage cap. `chatbot_overdue` is set by
    # services.subscription.subscription_service.process_overdue_subscriptions
    # once a past_due subscription's grace period (see GRACE_PERIOD_DAYS)
    # lapses with no successful payment — the dashboard itself is never
    # gated on this, only the actual chat-answering path. channel="test" is
    # exempt for the same reason it's exempt from the visitor-limit gate
    # below — that's the owner previewing their own bot, not a real visitor.
    if payload.channel != "test" and ctx.get("chatbot_overdue"):
        logger.info("chat.request.blocked_overdue company_id=%s channel=%s", company_id, payload.channel)
        return ChatResponse(
            reply=TECHNICAL_ISSUE_REPLY,
            session_id=payload.session_id,
            company_id=company_id,
            tools_used=[],
        )

    # ── Visitor limit gate — shared across widget/Messenger/Instagram/WhatsApp ─
    # Checked before the (expensive) agent build/invoke below. visitor_id is
    # the widget's persistent per-browser ID when present; every channel that
    # lacks one (and Messenger/Instagram/WhatsApp, which never send one) falls
    # back to session_id, which for those channels is already the platform's
    # own stable per-visitor ID (PSID/IGSID/wa_id). channel="test" is the
    # dashboard's own "test your bot" preview (Train AI) — never gated or
    # counted, since that's the owner testing, not a real visitor.
    visitor_key = (payload.visitor_id or payload.session_id).strip()
    allowed = payload.channel == "test" or await check_and_count_visitor(
        get_database(), company_id, payload.channel, visitor_key,
    )
    if not allowed:
        logger.info(
            "chat.request.blocked_visitor_limit company_id=%s channel=%s session_id=%s",
            company_id, payload.channel, payload.session_id,
        )
        return ChatResponse(
            reply=TECHNICAL_ISSUE_REPLY,
            session_id=payload.session_id,
            company_id=company_id,
            tools_used=[],
        )

    # ── Get (or build + cache) the agent for this company ────────────────────
    t_agent = time.monotonic()
    agent = await build_company_agent(company_id, company_ctx=ctx)
    elapsed_agent = int((time.monotonic() - t_agent) * 1000)
    logger.debug(
        "chat.agent.ready company_id=%s elapsed_ms=%d", company_id, elapsed_agent
    )

    # ── Session: track for cache TTL + visitor lead restore ──────────────────
    thread_id = f"{company_id}:{payload.session_id}"
    session = get_session(thread_id)
    if session is None:
        db_lead = await _get_session_lead_state(company_id, payload.session_id)

        # Returning visitor: carry forward contact info from a previous session
        # so the LLM is not asking for details it already has in MongoDB.
        if not db_lead.get("lead_captured") and payload.visitor_id:
            visitor_lead = await _get_visitor_lead_state(company_id, payload.visitor_id)
            if visitor_lead and visitor_lead.get("lead_captured"):
                db_lead = visitor_lead
                logger.info(
                    "chat.visitor.lead_restored company_id=%s visitor_id=%s session_id=%s",
                    company_id, payload.visitor_id, payload.session_id,
                )

        session = await create_or_refresh_session(
            thread_id=thread_id,
            company_id=company_id,
            company_ctx=ctx,
            lead_state=db_lead,
            user_timezone=(payload.user_timezone or "").strip() or None,
        )
    else:
        if payload.user_timezone:
            session.user_timezone = payload.user_timezone.strip() or None

    # ── Invoke agent — LLM is in full control ────────────────────────────────
    # Router passes ONLY the user's timezone — the one piece of context the LLM
    # cannot infer from conversation history.  Everything else (lead capture,
    # tool selection, appointment flow) is the LLM's responsibility via its
    # system prompt and the tools available to it.
    config = {"configurable": {"thread_id": thread_id}}
    register_thread_activity(thread_id)

    logger.info(
        "chat.agent.invoke company_id=%s session_id=%s thread_id=%s",
        company_id, payload.session_id, thread_id,
    )

    user_timezone = (payload.user_timezone or "").strip()
    input_messages: list[tuple[str, str]] = []

    # Inject current lead state so post-booking prompt rules have real data to act on.
    if session and session.lead_captured:
        lead_parts: list[str] = []
        if session.lead_name:
            lead_parts.append(f"name={session.lead_name!r}")
        if session.lead_phone:
            lead_parts.append(f"phone={session.lead_phone!r}")
        if session.lead_email:
            lead_parts.append(f"email={session.lead_email!r}")
        details = ", ".join(lead_parts) or "contact info on file"
        input_messages.append((
            "system",
            f"SESSION STATE — LEAD CAPTURED: This visitor has already shared their contact info "
            f"({details}). NEVER ask for their name, phone, or email again. "
            "NEVER offer to 'connect with an attorney' or 'schedule an appointment' — "
            "they are already in the pipeline. "
            "Answer their question, then close with: "
            "'Our team will be in touch. Is there anything else I can help with?'",
        ))

    if user_timezone:
        input_messages.append((
            "system",
            f"User timezone: {user_timezone} (auto-detected). "
            "Use this for all scheduling and slot display. "
            "Do not ask for timezone unless the user explicitly requests a change.",
        ))
    input_messages.append((
        "system",
        f"Current session_id: {payload.session_id!r}. When calling "
        "get_available_appointment_slots or get_slot_booking_link, always pass this exact "
        "value as the session_id argument — it lets a completed booking be matched back to "
        "this conversation's lead. Never ask the user for it or mention it to them.",
    ))
    input_messages.append(("user", payload.message))

    t_invoke = time.monotonic()
    try:
        result = await agent.ainvoke(
            {"messages": input_messages},
            config=config,
        )
    except Exception as exc:
        # Never leak the raw exception (LLM provider error codes/messages,
        # quota errors, stack traces, etc.) to the widget — log it for us,
        # show visitors a plain fallback instead. This covers any technical
        # failure (OpenAI quota/outage, tool errors, timeouts, ...), not just
        # the billing-overdue and usage-cap cases already handled above.
        logger.exception(
            "chat.agent.failed company_id=%s session_id=%s error=%s",
            company_id, payload.session_id, exc,
        )
        return ChatResponse(
            reply=TECHNICAL_ISSUE_REPLY,
            session_id=payload.session_id,
            company_id=company_id,
            tools_used=[],
        )

    elapsed_invoke = int((time.monotonic() - t_invoke) * 1000)

    # ── Extract the last AI reply ─────────────────────────────────────────────
    messages = result.get("messages", [])
    turn_messages = _slice_current_turn_messages(messages, payload.message)
    reply = ""
    for msg in reversed(turn_messages):
        if hasattr(msg, "content") and getattr(msg, "type", "") == "ai":
            reply = msg.content
            break
    if not reply and turn_messages:
        reply = str(turn_messages[-1].content)

    # ── Collect which tools were actually called this turn ────────────────────
    tools_used: list[str] = []
    for msg in turn_messages:
        if getattr(msg, "type", "") == "tool":
            name = getattr(msg, "name", "")
            if name and name not in tools_used:
                tools_used.append(name)

    elapsed_total = int((time.monotonic() - t_start) * 1000)
    logger.info(
        "chat.response.out company_id=%s session_id=%s reply_len=%d "
        "tools_used=%s invoke_ms=%d total_ms=%d",
        company_id, payload.session_id, len(reply),
        tools_used, elapsed_invoke, elapsed_total,
    )

    # ── Side-effect: extract lead info, update cache, persist ────────────────
    # Happens AFTER the LLM reply — does NOT influence the response content.
    # Best-effort: the agent already produced a real answer at this point, so
    # a failure here (DB hiccup, extraction error) must never turn a
    # successful reply into an error for the visitor — log and move on.
    # Skip LLM extraction for short acknowledgements that can't contain contact info.
    try:
        _stripped_lower = payload.message.strip().lower()
        if _stripped_lower in _SKIP_EXTRACTION_WORDS or len(_stripped_lower) < 4:
            message_lead = LeadInfo()
        else:
            with usage_scope(company_id, "lead_extraction"):
                message_lead = await extract_lead_info_async(payload.message)

        if message_lead.has_any:
            update_session_lead(
                thread_id=thread_id,
                name=message_lead.name,
                phone=message_lead.phone,
                email=message_lead.email,
            )

        await _persist_exchange(
            company_id=company_id,
            session_id=payload.session_id,
            user_message=payload.message,
            ai_reply=reply,
            tools_used=tools_used,
            lead_info=message_lead,
            visitor_id=payload.visitor_id,
            channel=payload.channel,
        )
    except Exception:
        logger.exception(
            "chat.post_reply_side_effects_failed company_id=%s session_id=%s",
            company_id, payload.session_id,
        )

    return ChatResponse(
        reply=reply,
        session_id=payload.session_id,
        company_id=company_id,
        tools_used=tools_used,
    )


# ── GET /chat/{company_id}/status ─────────────────────────────────────────────

@router.get(
    "/{company_id}/status",
    response_model=StatusResponse,
    summary="Agent + tool health for this company",
)
async def chat_status(company_id: str):
    """
    Returns the current health and readiness of the AI agent for a company:
    - Whether the company KB is trained and how many facts it holds
    - Which tools the agent has available
    - Whether the agent is currently cached (warm) or will need building on next request
    """
    logger.info("chat.status.check company_id=%s", company_id)

    ctx = await get_company_context(company_id)
    if ctx is None:
        logger.warning(
            "chat.status.rejected company_id=%s reason=company_not_found",
            company_id,
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Company not found.",
        )

    agent_cached    = company_id in _get_agent_cache()
    tools_available = get_cached_tool_names(company_id)
    if not tools_available:
        tools_available = [t.name for t in build_tools(company_id=company_id, company_ctx=ctx)]

    logger.info(
        "chat.status.ok company_id=%s company_name=%r is_trained=%s "
        "entries_stored=%d agent_cached=%s tools_available=%s",
        company_id, ctx["company_name"], ctx["is_trained"],
        ctx["entries_stored"], agent_cached, tools_available,
    )

    return StatusResponse(
        company_id=company_id,
        company_name=ctx["company_name"],
        company_type=ctx["company_type"],
        is_trained=ctx["is_trained"],
        entries_stored=ctx["entries_stored"],
        quality_score=ctx["quality_score"],
        categories=ctx["categories"],
        tools_available=tools_available,
        agent_cached=agent_cached,
    )


# ── Internal helpers ──────────────────────────────────────────────────────────

@router.get(
    "/{company_id}/history",
    response_model=ConversationHistoryResponse,
    summary="Conversation history by company",
)
async def conversation_history(
    company_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    auth_company_id: str = Depends(_require_dashboard_auth),
):
    """Return paginated conversation history for a company from `chat_sessions`."""
    if auth_company_id != company_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Access denied.")
    ctx = await get_company_context(company_id)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Company not found.",
        )

    db = get_database()
    query = {"company_id": company_id}
    total_sessions = await db["chat_sessions"].count_documents(query)

    docs = await (
        db["chat_sessions"]
        .find(query)
        .sort("updated_at", -1)
        .skip(offset)
        .limit(limit)
        .to_list(length=limit)
    )

    sessions: list[ConversationHistoryItem] = []
    for doc in docs:
        messages = [
            HistoryMessage(
                role=str(msg.get("role", "")),
                content=str(msg.get("content", "")),
                timestamp=msg.get("timestamp"),
                source=msg.get("source"),
            )
            for msg in doc.get("messages", [])
            if isinstance(msg, dict)
        ]
        tools_used_history = [
            [str(tool) for tool in turn_tools if isinstance(tool, str)]
            for turn_tools in doc.get("tools_used_history", [])
            if isinstance(turn_tools, list)
        ]
        sessions.append(
            ConversationHistoryItem(
                session_id=str(doc.get("session_id", "")),
                exchange_count=int(doc.get("exchange_count", 0)),
                lead_captured=bool(doc.get("lead_captured", False)),
                lead_name=doc.get("lead_name"),
                lead_phone=doc.get("lead_phone"),
                lead_email=doc.get("lead_email"),
                created_at=doc.get("created_at"),
                updated_at=doc.get("updated_at"),
                tools_used_history=tools_used_history,
                messages=messages,
                channel=doc.get("channel"),
                human_takeover=bool(doc.get("human_takeover", False)),
            )
        )

    logger.info(
        "chat.history.ok company_id=%s total_sessions=%d returned=%d limit=%d offset=%d",
        company_id, total_sessions, len(sessions), limit, offset,
    )
    return ConversationHistoryResponse(
        company_id=company_id,
        total_sessions=total_sessions,
        limit=limit,
        offset=offset,
        sessions=sessions,
    )


def _get_agent_cache() -> dict:
    """Access the agent cache dict for status checks (avoids circular import)."""
    from services.chatbot import agent as agent_module
    return agent_module._agent_cache


async def _persist_exchange(
    company_id: str,
    session_id: str,
    user_message: str,
    ai_reply: str,
    tools_used: list[str],
    lead_info: LeadInfo | None = None,
    visitor_id: str | None = None,
    channel: str = "widget",
) -> None:
    """
    Upsert this chat exchange into the `chat_sessions` MongoDB collection.

    Steps performed on every turn:
      1. Append user + AI messages to the session.
      2. Reuse lead info extracted during this turn (single LLM extraction).
      3. If new lead data is found, set `lead_captured = True` and store the
         contact fields (lead_name, lead_phone, lead_email) on the session.
      4. Upsert a document in the `leads` collection so the company can view
         all captured leads in one place.
    """
    try:
        db  = get_database()
        now = datetime.now(timezone.utc)

        # Reuse extracted lead info from chat() to avoid a second LLM call.
        if lead_info is None:
            with usage_scope(company_id, "lead_extraction"):
                lead_info = await extract_lead_info_async(user_message)

        # ── 2. Build the $set payload ─────────────────────────────────────────
        set_fields: dict = {"updated_at": now}
        if visitor_id:
            set_fields["visitor_id"] = visitor_id

        if lead_info.inquiry:
            set_fields["lead_message"] = lead_info.inquiry

        if lead_info.has_any:
            if lead_info.name:
                set_fields["lead_name"]  = lead_info.name
            if lead_info.phone:
                set_fields["lead_phone"] = lead_info.phone
            if lead_info.email:
                set_fields["lead_email"] = lead_info.email
            # A name alone is NOT enough — only flag lead_captured once we have
            # a real contact method (phone or email) that lets the team reach out.
            if lead_info.phone or lead_info.email:
                set_fields["lead_captured"] = True

            logger.debug(
                "chat.lead.detected company_id=%s session_id=%s "
                "lead_captured=%s name=%r phone=%r email=%r inquiry=%r",
                company_id, session_id,
                bool(lead_info.phone or lead_info.email),
                _mask_value(lead_info.name),
                _mask_value(lead_info.phone),
                _mask_value(lead_info.email),
                lead_info.inquiry,
            )

        # ── 3. Build the messages to append ───────────────────────────────────
        # If the same user message was already saved in the last 30 s (e.g. it was
        # stored during human takeover and is now being re-sent to the AI after
        # takeover is released), only append the AI reply to avoid a duplicate.
        doc_check = await db["chat_sessions"].find_one(
            {"company_id": company_id, "session_id": session_id},
            {"messages": {"$slice": -5}},
        )
        user_already_saved = False
        if doc_check:
            cutoff = now.timestamp() - 30
            for msg in doc_check.get("messages", []):
                if msg.get("role") == "user" and msg.get("content") == user_message:
                    ts = msg.get("timestamp")
                    if ts and hasattr(ts, "timestamp") and ts.timestamp() > cutoff:
                        user_already_saved = True
                        break

        new_messages = (
            [{"role": "assistant", "content": ai_reply, "timestamp": now}]
            if user_already_saved
            else [
                {"role": "user",      "content": user_message, "timestamp": now},
                {"role": "assistant", "content": ai_reply,     "timestamp": now},
            ]
        )

        # ── 4. Upsert the chat session document ───────────────────────────────
        result = await db["chat_sessions"].update_one(
            {"company_id": company_id, "session_id": session_id},
            {
                "$push": {
                    "messages":           {"$each": new_messages},
                    "tools_used_history": tools_used,
                },
                "$inc":  {"exchange_count": 1},
                "$set":  set_fields,
                "$setOnInsert": {
                    # IMPORTANT: do NOT duplicate fields that appear in $set.
                    # MongoDB forbids the same field path in both $set and
                    # $setOnInsert — it raises a WriteError and the ENTIRE
                    # write fails. visitor_id is already handled in $set above.
                    "company_id":  company_id,
                    "session_id":  session_id,
                    "created_at":  now,
                    "last_intent": None,
                },
            },
            upsert=True,
        )

        op = "inserted" if result.upserted_id else "updated"
        logger.info(
            "chat.session.%s company_id=%s session_id=%s tools_used=%s",
            op, company_id, session_id, tools_used,
        )

        if op == "inserted":
            # Brand-new chat session — notify regardless of whether a lead
            # (contact info) is ever captured during this conversation.
            await notification_service.create_chat_notification(db, company_id, session_id)

        # ── 5. Upsert into the `leads` collection only when a contact method exists ─
        # A lead needs an email or a phone number — a name alone isn't
        # actionable, so it stays on the chat session (lead_name, saved above)
        # until a contact method arrives in a later turn.
        if lead_info.has_any:
            # Merge with what earlier turns of this conversation already saved
            # on the session document, so a name (or inquiry) given before the
            # email/phone still ends up on the lead. Read from MongoDB rather
            # than the in-memory session cache, which a restart or a different
            # worker wouldn't have.
            saved = await db["chat_sessions"].find_one(
                {"company_id": company_id, "session_id": session_id},
                {"lead_name": 1, "lead_phone": 1, "lead_email": 1, "lead_message": 1},
            ) or {}
            effective_name  = lead_info.name  or saved.get("lead_name")
            effective_phone = lead_info.phone or saved.get("lead_phone")
            effective_email = lead_info.email or saved.get("lead_email")

            if not (effective_phone or effective_email):
                logger.info(
                    "chat.lead.skipped_no_contact company_id=%s session_id=%s",
                    company_id, session_id,
                )
                return

            lead_set: dict = {"updated_at": now}
            if effective_name:
                lead_set["name"]  = effective_name
            if effective_phone:
                lead_set["phone"] = effective_phone
            if effective_email:
                lead_set["email"] = effective_email

            lead_insert: dict = {
                "company_id":   company_id,
                "session_id":   session_id,
                "is_contacted": False,
                "created_at":   now,
                # Where the conversation happened (widget / messenger /
                # instagram / whatsapp / test) — named in the new-lead email.
                "source":       channel,
            }
            # This turn's inquiry wins; otherwise a brand-new lead picks up the
            # inquiry an earlier turn saved on the session. (A field can't be in
            # both $set and $setOnInsert, hence the either/or.)
            if lead_info.inquiry:
                lead_set["message"] = lead_info.inquiry
            elif saved.get("lead_message"):
                lead_insert["message"] = saved["lead_message"]

            existing_lead = await db["leads"].find_one_and_update(
                {"company_id": company_id, "session_id": session_id},
                {
                    "$set": lead_set,
                    "$setOnInsert": lead_insert,
                },
                upsert=True,
                return_document=ReturnDocument.BEFORE,
            )
            logger.info(
                "chat.lead.upserted company_id=%s session_id=%s",
                company_id, session_id,
            )

            if existing_lead is None:
                # This was a brand-new lead (not an update to an existing one) — notify.
                new_lead = await db["leads"].find_one(
                    {"company_id": company_id, "session_id": session_id},
                )
                if new_lead:
                    await notification_service.create_lead_notification(
                        db,
                        company_id,
                        str(new_lead["_id"]),
                        new_lead.get("name"),
                        new_lead.get("email") or new_lead.get("phone"),
                    )

            # Email the lead to the account owner — once per lead, as soon as
            # it exists (i.e. has an email or phone).
            # Runs in the background so the chat reply isn't delayed.
            task = asyncio.create_task(
                lead_service.maybe_email_owner_new_lead(db, company_id, session_id)
            )
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)

    except Exception as exc:
        # Never let a persistence failure break the chat reply
        logger.warning(
            "chat.session.persist_failed company_id=%s session_id=%s error=%s",
            company_id, session_id, exc,
        )


def _slice_current_turn_messages(messages: list, user_message: str) -> list:
    """Return messages from the latest matching human message onward."""
    if not messages:
        return []

    target = (user_message or "").strip()
    idx = -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if getattr(msg, "type", "") != "human":
            continue
        content = str(getattr(msg, "content", "")).strip()
        if target and content == target:
            idx = i
            break
        if not target:
            idx = i
            break

    return messages[idx:] if idx >= 0 else messages


def _mask_value(value: str | None, keep_tail: int = 2) -> str:
    if not value:
        return "none"
    if len(value) <= keep_tail:
        return "*" * len(value)
    return ("*" * (len(value) - keep_tail)) + value[-keep_tail:]



async def _get_session_lead_state(company_id: str, session_id: str) -> dict[str, str | bool | None]:
    """Read lead capture fields for this session, if they exist."""
    db = get_database()
    doc = await db["chat_sessions"].find_one(
        {"company_id": company_id, "session_id": session_id},
        {
            "_id": 0,
            "lead_captured": 1,
            "lead_name": 1,
            "lead_phone": 1,
            "lead_email": 1,
        },
    )
    if not doc:
        return {
            "lead_captured": False,
            "lead_name": None,
            "lead_phone": None,
            "lead_email": None,
        }
    return {
        "lead_captured": bool(doc.get("lead_captured", False)),
        "lead_name": doc.get("lead_name"),
        "lead_phone": doc.get("lead_phone"),
        "lead_email": doc.get("lead_email"),
    }


async def _get_visitor_lead_state(company_id: str, visitor_id: str) -> dict[str, str | bool | None] | None:
    """Return lead info from the visitor's most recent session that captured a contact.
    Used to avoid re-asking returning visitors for their name / phone / email.
    """
    db = get_database()
    doc = await db["chat_sessions"].find_one(
        {"company_id": company_id, "visitor_id": visitor_id, "lead_captured": True},
        {
            "_id": 0,
            "lead_captured": 1,
            "lead_name": 1,
            "lead_phone": 1,
            "lead_email": 1,
        },
        sort=[("updated_at", -1)],
    )
    if not doc:
        return None
    return {
        "lead_captured": bool(doc.get("lead_captured", False)),
        "lead_name":     doc.get("lead_name"),
        "lead_phone":    doc.get("lead_phone"),
        "lead_email":    doc.get("lead_email"),
    }


# ── Public widget endpoint ────────────────────────────────────────────────────

class WidgetChatRequest(BaseModel):
    message: str
    history: list = []


class WidgetChatResponse(BaseModel):
    answer: str
    session_id: str
    company_id: str


@widget_router.post("/ask", response_model=WidgetChatResponse, summary="Widget public chat")
async def widget_ask(
    payload: WidgetChatRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_visitor_id: str | None = Header(default=None, alias="X-Visitor-ID"),
    x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
):
    """
    Public endpoint used by the embedded widget script.
    - `X-API-Key`    — format: org-<company_id>
    - `X-Session-ID` — visitor session string (used for conversation memory)
    """
    if not x_api_key:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="X-API-Key header is required.")

    if x_api_key.startswith("org-"):
        company_id = x_api_key[4:]
    else:
        company_id = x_api_key

    if not ObjectId.is_valid(company_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Invalid API key format.")

    session_id = (x_session_id or "default").strip() or "default"

    # chat() already turns its own failures (LLM/agent errors, billing gates,
    # usage caps) into a friendly WidgetChatResponse-shaped reply. This wraps
    # the rest of this endpoint's own work too (session lookups, dashboard
    # websocket notifications) so ANY unexpected failure here still returns a
    # normal 200 with a friendly chat message instead of a raw error reaching
    # the widget.
    try:
        # Check human takeover — if active, store user message silently and return empty answer
        db = get_database()
        if await is_human_takeover(db, company_id, session_id):
            timestamp = await save_visitor_message(db, company_id, session_id, payload.message)
            await notify_visitor_message(company_id, session_id, payload.message, "widget", timestamp)
            return WidgetChatResponse(answer="", session_id=session_id, company_id=company_id)

        await notify_visitor_message(company_id, session_id, payload.message, "widget")
        await notify_ai_typing(company_id, session_id)

        chat_request = ChatRequest(
            session_id=session_id,
            visitor_id=(x_visitor_id or "").strip() or None,
            message=payload.message,
        )
        chat_response = await chat(company_id, chat_request)

        await notify_ai_reply(company_id, session_id, chat_response.reply, "widget")

        return WidgetChatResponse(
            answer=chat_response.reply,
            session_id=chat_response.session_id,
            company_id=chat_response.company_id,
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception(
            "widget_ask.failed company_id=%s session_id=%s", company_id, session_id,
        )
        return WidgetChatResponse(
            answer=TECHNICAL_ISSUE_REPLY, session_id=session_id, company_id=company_id,
        )


@widget_router.get("/history", summary="Widget session history")
async def widget_history(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
):
    """
    Return all messages for the current widget session so the widget
    can restore conversation history on page reload.
    - `X-API-Key`    — format: org-<company_id>
    - `X-Session-ID` — session string
    """
    if not x_api_key:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="X-API-Key header is required.")

    company_id = x_api_key[4:] if x_api_key.startswith("org-") else x_api_key
    if not ObjectId.is_valid(company_id):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Invalid API key format.")

    session_id = (x_session_id or "").strip()
    if not session_id:
        return {"messages": []}

    db = get_database()
    doc = await db["chat_sessions"].find_one(
        {"company_id": company_id, "session_id": session_id},
        {"_id": 0, "messages": 1},
    )
    if not doc:
        return {"messages": []}

    messages = [
        {"role": msg.get("role", ""), "text": msg.get("content", ""), "source": msg.get("source")}
        for msg in doc.get("messages", [])
        if isinstance(msg, dict) and msg.get("role") in ("user", "assistant")
    ]
    return {"messages": messages}
