from __future__ import annotations

import json
import secrets
import time
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import ConflictError
from app.core.logging import get_logger
from app.schemas.bookings import BookingCreate, BookingRead
from app.schemas.chat import ChatMessage, ChatResponse, SourceChunk
from app.services.booking import BookingService
from app.services.embeddings import EmbeddingProvider
from app.services.llm import LLMClient, LLMCompletion, Message, ToolCall
from app.services.memory import ChatMemory, dump_messages
from app.services.prompts import (
    BOOKING_TOOL,
    BOOKING_TOOL_NAME,
    NO_CONTEXT_BLOCK,
    SYSTEM_PROMPT,
)
from app.services.vector_store import SearchHit, VectorStore

logger = get_logger(__name__)

MAX_TOOL_ROUNDS = 2
_SNIPPET_LIMIT = 1500


class ChatService:
    """Answers a chat message with retrieval, memory and an optional booking."""

    def __init__(
        self,
        settings: Settings,
        memory: ChatMemory,
        embedder: EmbeddingProvider,
        vector_store: VectorStore,
        llm: LLMClient,
        bookings: BookingService,
    ) -> None:
        self._settings = settings
        self._memory = memory
        self._embedder = embedder
        self._vector_store = vector_store
        self._llm = llm
        self._bookings = bookings

    async def answer(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> ChatResponse:
        started = time.perf_counter()
        conversation = conversation_id or secrets.token_hex(16)
        history = await self._memory.get_messages(conversation)

        hits = await self._retrieve(
            message,
            top_k=top_k or self._settings.rag_top_k,
            document_ids=document_ids,
        )
        messages: list[Message] = [
            {"role": "system", "content": self._system_prompt(hits)},
            *dump_messages(history),
            {"role": "user", "content": message},
        ]

        completion, bookings = await self._run_llm(messages, conversation)
        answer_text = completion.content.strip() or self._fallback_answer(bookings)

        await self._memory.append(
            conversation,
            ChatMessage(role="user", content=message),
            ChatMessage(role="assistant", content=answer_text),
        )

        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Answered conversation=%s sources=%d bookings=%d latency_ms=%d",
            conversation,
            len(hits),
            len(bookings),
            latency_ms,
        )
        return ChatResponse(
            conversation_id=conversation,
            answer=answer_text,
            sources=[self._to_source(hit) for hit in hits],
            booking=bookings[-1] if bookings else None,
            latency_ms=latency_ms,
        )

    async def history(self, conversation_id: str) -> list[ChatMessage]:
        return await self._memory.get_messages(conversation_id)

    async def reset(self, conversation_id: str) -> None:
        await self._memory.clear(conversation_id)

    async def _retrieve(
        self, message: str, *, top_k: int, document_ids: list[str] | None
    ) -> list[SearchHit]:
        query_vector = await self._embedder.embed_query(message)
        threshold = self._settings.rag_score_threshold
        return await self._vector_store.search(
            query_vector,
            top_k=top_k,
            document_ids=document_ids,
            score_threshold=threshold if threshold > 0 else None,
        )

    def _system_prompt(self, hits: list[SearchHit]) -> str:
        if hits:
            blocks = [
                f"[{index}] {hit.filename} (chunk {hit.chunk_index}, "
                f"relevance {hit.score:.2f})\n{hit.text.strip()}"
                for index, hit in enumerate(hits, start=1)
            ]
            context = "\n\n".join(blocks)
        else:
            context = NO_CONTEXT_BLOCK

        today = datetime.now(UTC).date().isoformat()
        return SYSTEM_PROMPT.format(today=today, context=context)

    async def _run_llm(
        self, messages: list[Message], conversation_id: str
    ) -> tuple[LLMCompletion, list[BookingRead]]:
        bookings: list[BookingRead] = []
        completion = await self._llm.complete(messages, tools=[BOOKING_TOOL])

        rounds = 0
        while completion.tool_calls and rounds < MAX_TOOL_ROUNDS:
            rounds += 1
            messages.append(self._assistant_tool_message(completion))
            for call in completion.tool_calls:
                result, booking = await self._execute_tool(call, conversation_id)
                if booking is not None:
                    bookings.append(booking)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, default=str),
                    }
                )
            completion = await self._llm.complete(messages, tools=[BOOKING_TOOL])

        return completion, bookings

    @staticmethod
    def _assistant_tool_message(completion: LLMCompletion) -> Message:
        tool_calls: list[dict[str, Any]] = []
        for call in completion.tool_calls:
            entry: dict[str, Any] = {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            if call.extra_content is not None:
                entry["extra_content"] = call.extra_content
            tool_calls.append(entry)
        return {
            "role": "assistant",
            "content": completion.content or None,
            "tool_calls": tool_calls,
        }

    async def _execute_tool(
        self, call: ToolCall, conversation_id: str
    ) -> tuple[dict[str, Any], BookingRead | None]:
        if call.name != BOOKING_TOOL_NAME:
            return {"status": "error", "message": f"Unknown tool '{call.name}'."}, None

        try:
            payload = BookingCreate.model_validate_json(call.arguments)
        except ValidationError as exc:
            return {
                "status": "error",
                "message": "The booking details are invalid. Ask the user to confirm them.",
                "errors": [
                    {"field": ".".join(str(part) for part in error["loc"]), "error": error["msg"]}
                    for error in exc.errors()
                ],
            }, None

        try:
            booking = await self._bookings.create(payload, conversation_id)
        except ConflictError as exc:
            return {"status": "conflict", "message": exc.message}, None

        return {
            "status": "confirmed",
            "booking_id": booking.id,
            "name": booking.name,
            "email": booking.email,
            "interview_date": booking.interview_date.isoformat(),
            "interview_time": booking.interview_time.strftime("%H:%M"),
            "timezone": booking.timezone,
        }, booking

    @staticmethod
    def _fallback_answer(bookings: list[BookingRead]) -> str:
        if bookings:
            booking = bookings[-1]
            return (
                f"Your interview is booked for {booking.interview_date.isoformat()} "
                f"at {booking.interview_time.strftime('%H:%M')} ({booking.timezone}). "
                f"A confirmation will be sent to {booking.email}."
            )
        return "I could not produce an answer for that. Could you rephrase the question?"

    @staticmethod
    def _to_source(hit: SearchHit) -> SourceChunk:
        return SourceChunk(
            document_id=hit.document_id,
            filename=hit.filename,
            chunk_index=hit.chunk_index,
            score=round(hit.score, 4),
            text=hit.text[:_SNIPPET_LIMIT],
        )
