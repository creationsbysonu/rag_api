from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import openai
from openai import AsyncOpenAI
from openai.types import CreateEmbeddingResponse
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


_RETRY_AFTER_PATTERN = re.compile(r"retry in ([0-9.]+)s", re.IGNORECASE)


def _retry_wait(retry_state: RetryCallState) -> float:
    """Wait for the time Gemini asks on a rate limit, else back off step by step."""
    exc = retry_state.outcome.exception() if retry_state.outcome is not None else None
    if isinstance(exc, openai.RateLimitError):
        response = getattr(exc, "response", None)
        retry_after = response.headers.get("retry-after") if response is not None else None
        if retry_after is not None:
            try:
                return min(float(retry_after), 65.0) + 1.0
            except ValueError:
                pass
        match = _RETRY_AFTER_PATTERN.search(str(exc))
        if match is not None:
            return min(float(match.group(1)), 65.0) + 1.0
    return float(wait_exponential(multiplier=1, min=2, max=30)(retry_state))


class EmbeddingProvider(Protocol):
    """Embedding client interface."""

    dimensions: int

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def aclose(self) -> None: ...


class OpenAIEmbedder:
    """OpenAI-compatible embedding client with batches and retries."""

    def __init__(self, settings: Settings) -> None:
        if settings.openai_api_key is None:
            raise ExternalServiceError("OPENAI_API_KEY is required to generate embeddings.")
        self._client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            base_url=settings.openai_base_url,
            timeout=60.0,
            max_retries=2,
        )
        self._model = settings.embedding_model
        self._batch_size = settings.embedding_batch_size
        self.dimensions = settings.embedding_dimensions
        # OpenAI text-embedding-3 and Gemini embedding models accept a size.
        self._supports_dimensions = self._model.startswith(("text-embedding-3", "gemini-embedding"))

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors.extend(await self._embed_batch(batch))
            logger.debug("Embedded %d/%d chunks", min(start + len(batch), len(texts)), len(texts))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        vectors = await self._embed_batch([text])
        return vectors[0]

    async def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        kwargs: dict[str, object] = {}
        if self._supports_dimensions:
            kwargs["dimensions"] = self.dimensions

        try:
            response = await self._call(batch, kwargs)
        except openai.OpenAIError as exc:
            raise ExternalServiceError(f"Embedding request failed: {exc}") from exc

        indices = [getattr(item, "index", None) for item in response.data]
        if all(isinstance(index, int) for index in indices):
            ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
        else:
            ordered = list(response.data)
        vectors = [list(item.embedding) for item in ordered]
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise ExternalServiceError(
                    f"Embedding model returned {len(vector)} dimensions, "
                    f"expected {self.dimensions}. Check EMBEDDING_DIMENSIONS."
                )
        return vectors

    @retry(
        retry=retry_if_exception_type(
            (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)
        ),
        wait=_retry_wait,
        stop=stop_after_attempt(8),
        reraise=True,
    )
    async def _call(self, batch: list[str], kwargs: dict[str, object]) -> CreateEmbeddingResponse:
        response = await self._client.embeddings.create(
            model=self._model,
            input=batch,
            **kwargs,  # type: ignore[arg-type]
        )
        return response

    async def aclose(self) -> None:
        await self._client.close()
