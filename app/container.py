from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.db.session import create_engine, create_schema, create_session_factory
from app.repositories.bookings import BookingRepository
from app.repositories.documents import DocumentRepository
from app.services.booking import BookingService
from app.services.embeddings import EmbeddingProvider, OpenAIEmbedder
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient, OpenAILLM
from app.services.memory import ChatMemory, RedisChatMemory
from app.services.rag import ChatService
from app.services.vector_store import QdrantVectorStore, VectorStore


@dataclass(slots=True)
class Container:
    """Shared services created once at startup."""

    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    vector_store: VectorStore
    embedder: EmbeddingProvider
    llm: LLMClient
    memory: ChatMemory
    documents: DocumentRepository
    bookings: BookingRepository
    ingestion: IngestionService
    booking: BookingService
    chat: ChatService

    async def aclose(self) -> None:
        for closer in (self.llm, self.embedder, self.memory, self.vector_store):
            with suppress(Exception):
                await closer.aclose()
        await self.engine.dispose()


ContainerBuilder = Callable[[Settings], Awaitable[Container]]


async def build_container(settings: Settings) -> Container:
    """Create all services and check the connections on startup."""
    engine = create_engine(settings.database_url)
    vector_store: QdrantVectorStore | None = None
    memory: RedisChatMemory | None = None
    embedder: OpenAIEmbedder | None = None
    llm: OpenAILLM | None = None

    try:
        await create_schema(engine)
        session_factory = create_session_factory(engine)

        vector_store = QdrantVectorStore.from_settings(settings)
        await vector_store.ensure_collection(settings.embedding_dimensions)

        memory = RedisChatMemory.from_settings(settings)
        if not await memory.ping():
            raise ExternalServiceError("Redis is not reachable; conversation memory needs it.")

        embedder = OpenAIEmbedder(settings)
        llm = OpenAILLM(settings)

        documents = DocumentRepository(session_factory)
        bookings = BookingRepository(session_factory)
        booking_service = BookingService(bookings)

        return Container(
            settings=settings,
            engine=engine,
            session_factory=session_factory,
            vector_store=vector_store,
            embedder=embedder,
            llm=llm,
            memory=memory,
            documents=documents,
            bookings=bookings,
            ingestion=IngestionService(settings, documents, vector_store, embedder),
            booking=booking_service,
            chat=ChatService(
                settings,
                memory=memory,
                embedder=embedder,
                vector_store=vector_store,
                llm=llm,
                bookings=booking_service,
            ),
        )
    except Exception:
        for resource in (llm, embedder, memory, vector_store):
            if resource is not None:
                with suppress(Exception):
                    await resource.aclose()
        await engine.dispose()
        raise
