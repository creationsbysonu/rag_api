from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.bookings import BookingRead


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    conversation_id: str | None = Field(
        default=None,
        max_length=64,
        description="Reuse an existing conversation id to continue a multi-turn chat.",
    )
    message: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[str] | None = Field(
        default=None,
        max_length=20,
        description="Optional restriction of retrieval to specific document ids.",
    )


class SourceChunk(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float
    text: str


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[SourceChunk]
    booking: BookingRead | None = None
    latency_ms: int


class ChatHistoryResponse(BaseModel):
    conversation_id: str
    messages: list[ChatMessage]


class ChatResetResponse(BaseModel):
    conversation_id: str
    cleared: bool
    cleared_at: datetime
