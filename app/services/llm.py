from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import openai
from openai import AsyncOpenAI
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError

Message = dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LLMCompletion:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()


class LLMClient(Protocol):
    """Chat completion client interface."""

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Message] | None = None,
        temperature: float | None = None,
    ) -> LLMCompletion: ...

    async def aclose(self) -> None: ...


class OpenAILLM:
    """OpenAI-compatible client for chat answers and tool calls."""

    def __init__(self, settings: Settings) -> None:
        if settings.openai_api_key is None:
            raise ExternalServiceError("OPENAI_API_KEY is required to call the LLM.")
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            timeout=60.0,
            max_retries=2,
        )
        self._model = settings.llm_model
        self._temperature = settings.llm_temperature

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Message] | None = None,
        temperature: float | None = None,
    ) -> LLMCompletion:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": list(messages),
            "temperature": self._temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = list(tools)
            kwargs["tool_choice"] = "auto"

        try:
            response = await self._call(kwargs)
        except openai.OpenAIError as exc:
            raise ExternalServiceError(f"LLM request failed: {exc}") from exc

        if not response.choices:
            raise ExternalServiceError("LLM returned no choices.")

        message = response.choices[0].message
        tool_calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
                extra_content=getattr(call, "extra_content", None),
            )
            for call in (message.tool_calls or [])
            if call.type == "function"
        )
        return LLMCompletion(content=message.content or "", tool_calls=tool_calls)

    @retry(
        retry=retry_if_exception_type(
            (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
        ),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def _call(self, kwargs: dict[str, Any]) -> Any:
        return await self._client.chat.completions.create(**kwargs)

    async def aclose(self) -> None:
        await self._client.close()
