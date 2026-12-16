from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter

from app.api.deps import ContainerDep
from app.schemas.chat import (
    ChatHistoryResponse,
    ChatRequest,
    ChatResetResponse,
    ChatResponse,
)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse, summary="Ask a grounded, multi-turn question")
async def chat(payload: ChatRequest, container: ContainerDep) -> ChatResponse:
    return await container.chat.answer(
        message=payload.message,
        conversation_id=payload.conversation_id,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )


@router.get(
    "/{conversation_id}/history",
    response_model=ChatHistoryResponse,
    summary="Read the conversation memory",
)
async def get_history(conversation_id: str, container: ContainerDep) -> ChatHistoryResponse:
    messages = await container.chat.history(conversation_id)
    return ChatHistoryResponse(conversation_id=conversation_id, messages=messages)


@router.delete(
    "/{conversation_id}",
    response_model=ChatResetResponse,
    summary="Clear a conversation's memory",
)
async def reset_conversation(conversation_id: str, container: ContainerDep) -> ChatResetResponse:
    await container.chat.reset(conversation_id)
    return ChatResetResponse(
        conversation_id=conversation_id,
        cleared=True,
        cleared_at=datetime.now(UTC),
    )
