from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from qdrant_client import AsyncQdrantClient, models

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class VectorRecord:
    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchHit:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorStore(Protocol):
    """Vector store interface."""

    async def ensure_collection(self, dimensions: int) -> None: ...

    async def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int,
        document_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchHit]: ...

    async def delete_by_document(self, document_id: str) -> None: ...

    async def health(self) -> bool: ...

    async def aclose(self) -> None: ...


class QdrantVectorStore:
    """Qdrant vector store with filtering by document id."""

    def __init__(
        self,
        *,
        collection: str,
        url: str | None,
        api_key: str | None,
        local_path: str | None,
    ) -> None:
        self._collection = collection
        self._client = AsyncQdrantClient(
            url=None if local_path else url,
            api_key=None if local_path else api_key,
            path=local_path,
            timeout=30,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> QdrantVectorStore:
        return cls(
            collection=settings.qdrant_collection,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
            local_path=settings.qdrant_local_path,
        )

    async def ensure_collection(self, dimensions: int) -> None:
        try:
            exists = await self._client.collection_exists(self._collection)
            if not exists:
                await self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=models.VectorParams(
                        size=dimensions, distance=models.Distance.COSINE
                    ),
                )
                logger.info("Created Qdrant collection %s (dim=%d)", self._collection, dimensions)
                return

            info = await self._client.get_collection(self._collection)
            vectors = info.config.params.vectors
            size = vectors.size if isinstance(vectors, models.VectorParams) else None
            if size is not None and size != dimensions:
                raise ExternalServiceError(
                    f"Qdrant collection '{self._collection}' has dimension {size}, "
                    f"but EMBEDDING_DIMENSIONS is {dimensions}."
                )
        except ExternalServiceError:
            raise
        except Exception as exc:
            raise ExternalServiceError(f"Qdrant is not reachable: {exc}") from exc

    async def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        points = [
            models.PointStruct(id=record.id, vector=record.vector, payload=record.payload)
            for record in records
        ]
        try:
            await self._client.upsert(collection_name=self._collection, points=points, wait=True)
        except Exception as exc:
            raise ExternalServiceError(f"Failed to write vectors to Qdrant: {exc}") from exc

    async def search(
        self,
        vector: list[float],
        *,
        top_k: int,
        document_ids: Sequence[str] | None = None,
        score_threshold: float | None = None,
    ) -> list[SearchHit]:
        query_filter: models.Filter | None = None
        if document_ids:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=list(document_ids)),
                    )
                ]
            )

        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=vector,
                limit=top_k,
                query_filter=query_filter,
                score_threshold=score_threshold,
                with_payload=True,
            )
        except Exception as exc:
            raise ExternalServiceError(f"Vector search failed: {exc}") from exc

        hits: list[SearchHit] = []
        for point in response.points:
            payload = point.payload or {}
            text = payload.get("text")
            if not isinstance(text, str):
                continue
            hits.append(
                SearchHit(
                    document_id=str(payload.get("document_id", "")),
                    filename=str(payload.get("filename", "unknown")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                    text=text,
                    score=float(point.score),
                )
            )
        return hits

    async def delete_by_document(self, document_id: str) -> None:
        try:
            await self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id", match=models.MatchValue(value=document_id)
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            logger.warning("Could not delete vectors for document %s: %s", document_id, exc)

    async def health(self) -> bool:
        try:
            return await self._client.collection_exists(self._collection)
        except Exception:
            return False

    async def aclose(self) -> None:
        await self._client.close()
