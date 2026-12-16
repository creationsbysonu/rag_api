from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Protocol

from redis.asyncio import Redis

from app.core.config import Settings
from app.core.logging import get_logger
from app.schemas.chat import ChatMessage

logger = get_logger(__name__)


class ChatMemory(Protocol):
    """Chat memory interface."""

    async def get_messages(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[ChatMessage]: ...

    async def append(self, conversation_id: str, *messages: ChatMessage) -> None: ...

    async def clear(self, conversation_id: str) -> None: ...

    async def ping(self) -> bool: ...

    async def aclose(self) -> None: ...


class RedisChatMemory:
    """Stores each conversation in a Redis list with a TTL and a max length."""

    def __init__(
        self,
        redis: Redis,
        *,
        ttl_seconds: int,
        max_turns: int,
        key_prefix: str = "chat:memory:",
    ) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._max_messages = max_turns * 2
        self._prefix = key_prefix

    @classmethod
    def from_settings(cls, settings: Settings) -> RedisChatMemory:
        redis: Redis = Redis.from_url(settings.redis_url, decode_responses=True)
        return cls(
            redis,
            ttl_seconds=settings.memory_ttl_seconds,
            max_turns=settings.memory_max_turns,
        )

    def _key(self, conversation_id: str) -> str:
        return f"{self._prefix}{conversation_id}"

    async def get_messages(
        self, conversation_id: str, *, limit: int | None = None
    ) -> list[ChatMessage]:
        start = -(limit if limit is not None else self._max_messages)
        raw_messages = await self._redis.lrange(self._key(conversation_id), start, -1)
        messages: list[ChatMessage] = []
        for raw in raw_messages:
            try:
                messages.append(ChatMessage.model_validate(json.loads(raw)))
            except (ValueError, TypeError):
                logger.warning(
                    "Skipping malformed memory entry for conversation %s", conversation_id
                )
        return messages

    async def append(self, conversation_id: str, *messages: ChatMessage) -> None:
        if not messages:
            return
        key = self._key(conversation_id)
        payload = [message.model_dump_json() for message in messages]
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(key, *payload)
            pipe.ltrim(key, -self._max_messages, -1)
            pipe.expire(key, self._ttl)
            await pipe.execute()

    async def clear(self, conversation_id: str) -> None:
        await self._redis.delete(self._key(conversation_id))

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False

    async def aclose(self) -> None:
        await self._redis.aclose()


def dump_messages(messages: Sequence[ChatMessage]) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.content} for message in messages]
