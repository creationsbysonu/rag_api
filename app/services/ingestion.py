from __future__ import annotations

import asyncio
import hashlib
from uuid import uuid4

from app.core.config import Settings
from app.core.enums import ChunkingStrategy
from app.core.exceptions import (
    DocumentTooLargeError,
    EmptyDocumentError,
    ExternalServiceError,
    NotFoundError,
    ValidationFailed,
)
from app.core.logging import get_logger
from app.repositories.documents import DocumentRepository
from app.schemas.documents import DocumentChunkRead, DocumentRead
from app.services.chunking import build_chunker
from app.services.embeddings import EmbeddingProvider
from app.services.extraction import detect_extension, extract_text
from app.services.vector_store import VectorRecord, VectorStore

logger = get_logger(__name__)

_VECTOR_PAYLOAD_TEXT_LIMIT = 8000


class IngestionService:
    """Extracts text, splits chunks, embeds them and stores vectors plus metadata."""

    def __init__(
        self,
        settings: Settings,
        documents: DocumentRepository,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self._settings = settings
        self._documents = documents
        self._vector_store = vector_store
        self._embedder = embedder

    async def ingest(
        self,
        *,
        filename: str,
        content_type: str | None,
        data: bytes,
        strategy: ChunkingStrategy,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> DocumentRead:
        detect_extension(filename)
        if not data:
            raise EmptyDocumentError("The uploaded file is empty.")

        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise DocumentTooLargeError(
                f"File exceeds the {self._settings.max_upload_mb} MB upload limit.",
                details={"size_bytes": len(data), "max_bytes": max_bytes},
            )

        resolved_size = chunk_size or self._settings.default_chunk_size
        resolved_overlap = (
            self._settings.default_chunk_overlap if chunk_overlap is None else chunk_overlap
        )
        if resolved_overlap >= resolved_size:
            raise ValidationFailed("chunk_overlap must be smaller than chunk_size")

        text = await asyncio.to_thread(extract_text, filename=filename, content=data)
        chunks = build_chunker(strategy, resolved_size, resolved_overlap).split(text)
        if not chunks:
            raise EmptyDocumentError("The document produced no chunks.")

        document = await self._documents.create(
            filename=filename,
            content_type=content_type,
            size_bytes=len(data),
            checksum=hashlib.sha256(data).hexdigest(),
            strategy=strategy,
            chunk_size=resolved_size,
            chunk_overlap=resolved_overlap,
        )

        try:
            vectors = await self._embedder.embed_documents(chunks)
            if len(vectors) != len(chunks):
                raise ExternalServiceError("Embedding provider returned an unexpected batch size.")

            vector_ids = [str(uuid4()) for _ in chunks]
            records = [
                VectorRecord(
                    id=vector_id,
                    vector=vector,
                    payload={
                        "document_id": document.id,
                        "filename": filename,
                        "chunk_index": index,
                        "chunking_strategy": strategy.value,
                        "text": chunk[:_VECTOR_PAYLOAD_TEXT_LIMIT],
                    },
                )
                for index, (vector_id, chunk, vector) in enumerate(
                    zip(vector_ids, chunks, vectors, strict=True)
                )
            ]

            await self._vector_store.upsert(records)
            await self._documents.save_chunks(
                document.id,
                [(vector_id, chunk) for vector_id, chunk in zip(vector_ids, chunks, strict=True)],
            )
            await self._documents.mark_ready(document.id, len(chunks))
        except Exception as exc:
            logger.exception("Ingestion failed for document %s", document.id)
            await self._documents.mark_failed(document.id, str(exc))
            await self._vector_store.delete_by_document(document.id)
            raise

        logger.info(
            "Ingested document %s (%s) as %d chunks using %s",
            document.id,
            filename,
            len(chunks),
            strategy.value,
        )
        stored = await self._documents.get(document.id)
        if stored is None:  # pragma: no cover - row was just written
            raise NotFoundError("Document disappeared after ingestion.")
        return DocumentRead.model_validate(stored)

    async def get(self, document_id: str) -> DocumentRead:
        document = await self._documents.get(document_id)
        if document is None:
            raise NotFoundError(f"Document '{document_id}' was not found.")
        return DocumentRead.model_validate(document)

    async def list_documents(self, *, limit: int, offset: int) -> tuple[list[DocumentRead], int]:
        documents, total = await self._documents.list_documents(limit=limit, offset=offset)
        return [DocumentRead.model_validate(document) for document in documents], total

    async def chunks(self, document_id: str) -> list[DocumentChunkRead]:
        await self.get(document_id)
        chunks = await self._documents.list_chunks(document_id)
        return [DocumentChunkRead.model_validate(chunk) for chunk in chunks]

    async def delete(self, document_id: str) -> None:
        await self.get(document_id)
        await self._vector_store.delete_by_document(document_id)
        await self._documents.delete(document_id)
