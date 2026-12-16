from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.enums import ChunkingStrategy, DocumentStatus
from app.db.models import Document, DocumentChunk


class DocumentRepository:
    """SQL queries for documents and chunks."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def create(
        self,
        *,
        filename: str,
        content_type: str | None,
        size_bytes: int,
        checksum: str,
        strategy: ChunkingStrategy,
        chunk_size: int,
        chunk_overlap: int,
    ) -> Document:
        async with self._session_factory() as session:
            document = Document(
                filename=filename,
                content_type=content_type,
                size_bytes=size_bytes,
                checksum=checksum,
                chunking_strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                status=DocumentStatus.PROCESSING,
            )
            session.add(document)
            await session.commit()
            await session.refresh(document)
            return document

    async def save_chunks(self, document_id: str, chunks: Sequence[tuple[str, str]]) -> int:
        """Store (vector_id, content) pairs; the vector id is also the chunk row id."""
        async with self._session_factory() as session:
            existing = await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            for chunk in existing:
                await session.delete(chunk)
            await session.flush()

            session.add_all(
                DocumentChunk(
                    id=chunk_id,
                    document_id=document_id,
                    chunk_index=index,
                    content=content,
                    char_count=len(content),
                )
                for index, (chunk_id, content) in enumerate(chunks)
            )
            await session.commit()
            return len(chunks)

    async def mark_ready(self, document_id: str, chunk_count: int) -> None:
        async with self._session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return
            document.status = DocumentStatus.READY
            document.chunk_count = chunk_count
            document.error = None
            await session.commit()

    async def mark_failed(self, document_id: str, error: str) -> None:
        async with self._session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return
            document.status = DocumentStatus.FAILED
            document.error = error[:1000]
            document.updated_at = datetime.now(UTC)
            await session.commit()

    async def get(self, document_id: str) -> Document | None:
        async with self._session_factory() as session:
            return await session.get(Document, document_id)

    async def list_documents(self, *, limit: int, offset: int) -> tuple[list[Document], int]:
        async with self._session_factory() as session:
            total = await session.scalar(select(func.count()).select_from(Document)) or 0
            result = await session.scalars(
                select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
            )
            return list(result), int(total)

    async def delete(self, document_id: str) -> bool:
        async with self._session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return False
            await session.delete(document)
            await session.commit()
            return True

    async def list_chunks(self, document_id: str) -> list[DocumentChunk]:
        async with self._session_factory() as session:
            result = await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
            return list(result)
