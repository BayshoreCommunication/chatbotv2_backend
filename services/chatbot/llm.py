"""
services/chatbot/llm.py
────────────────────────
Central LLM and embeddings instance shared by the agent and any other
service that needs them.

Token usage is logged at INFO level through a custom callback so every
request leaves an audit trail in the logs, and is recorded against the
company the call was made for (services/token_usage_service.py) — chat-model
calls through the callback, embeddings through _CountingEmbeddings.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from config import settings
from services import token_usage_service

logger = logging.getLogger(__name__)


# ── Token-usage logging callback ──────────────────────────────────────────────

class _TokenLoggerCallback(BaseCallbackHandler):
    """Logs prompt/completion/total token counts after every LLM call and
    records them against the current company (token_usage_service)."""

    # Run in the caller's context (not a thread pool), so the company scope
    # set by token_usage_service.usage_scope() is visible here.
    run_inline = True

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            llm_output = response.llm_output or {}
            usage = llm_output.get("token_usage") or {}
            prompt_tokens     = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            cached_tokens     = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

            # Some paths (e.g. streaming) leave llm_output empty but put the
            # counts on the message itself.
            if not prompt_tokens and not completion_tokens:
                for generations in response.generations or []:
                    for gen in generations:
                        meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                        prompt_tokens     += int(meta.get("input_tokens") or 0)
                        completion_tokens += int(meta.get("output_tokens") or 0)
                        cached_tokens     += int((meta.get("input_token_details") or {}).get("cache_read") or 0)

            logger.info(
                "chatbot.llm.token_usage prompt_tokens=%s "
                "completion_tokens=%s total_tokens=%s",
                prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
            )
            token_usage_service.record_usage(
                model=llm_output.get("model_name") or CHAT_MODEL,
                input_tokens=prompt_tokens,
                cached_input_tokens=cached_tokens,
                output_tokens=completion_tokens,
            )
        except Exception:
            pass  # never crash the agent over a logging failure


_token_logger = _TokenLoggerCallback()

CHAT_MODEL = "gpt-4o-mini"       # swap to "gpt-4o" for higher quality
EMBEDDING_MODEL = "text-embedding-3-small"


# ── Chat model (used by the ReAct agent) ─────────────────────────────────────
llm = ChatOpenAI(
    model=CHAT_MODEL,
    temperature=0.7,            # lower = more consistent / factual
    openai_api_key=settings.OPENAI_API_KEY,
    max_retries=3,              # auto-retry on transient 5xx / network errors
    callbacks=[_token_logger],
)

# ── Embeddings (used by the Pinecone knowledge-base tool) ────────────────────
# IMPORTANT: dimensions=1024 must match your Pinecone index dimension.
# text-embedding-3-small natively outputs 1536 but supports truncation via `dimensions`.
class _CountingEmbeddings(OpenAIEmbeddings):
    """OpenAIEmbeddings that records the tokens it sends against the current
    company. OpenAI's embeddings response carries no usage LangChain exposes,
    so the input is counted locally with tiktoken (embeddings bill input only).
    embed_query / aembed_query go through these two methods, so they're
    counted too, exactly once."""

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs: Any) -> list[list[float]]:
        result = super().embed_documents(texts, chunk_size, **kwargs)
        _record_embedding_tokens(texts)
        return result

    async def aembed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs: Any) -> list[list[float]]:
        result = await super().aembed_documents(texts, chunk_size, **kwargs)
        _record_embedding_tokens(texts)
        return result


_encoding = None


def _record_embedding_tokens(texts: list[str]) -> None:
    global _encoding
    try:
        if _encoding is None:
            import tiktoken
            _encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)
        tokens = sum(len(_encoding.encode(t)) for t in texts)
        token_usage_service.record_usage(
            model=EMBEDDING_MODEL, input_tokens=tokens, feature="embeddings",
        )
    except Exception:
        logger.debug("chatbot.embeddings.count_failed", exc_info=True)


embeddings = _CountingEmbeddings(
    model=EMBEDDING_MODEL,
    dimensions=1024,
    openai_api_key=settings.OPENAI_API_KEY,
)

logger.info(
    "chatbot.llm.ready model=gpt-4o-mini temperature=0.7 "
    "embedding_model=text-embedding-3-small embedding_dimensions=1024"
)
