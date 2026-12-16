from __future__ import annotations

from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import fakeredis.aioredis
import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from redis.asyncio import Redis

from app.container import Container
from app.core.config import Settings
from app.db.session import create_engine, create_schema, create_session_factory
from app.main import create_app
from app.repositories.bookings import BookingRepository
from app.repositories.documents import DocumentRepository
from app.services.booking import BookingService
from app.services.embeddings import EmbeddingProvider
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient
from app.services.memory import RedisChatMemory
from app.services.rag import ChatService
from app.services.vector_store import QdrantVectorStore
from tests.fakes import HashingEmbedder, StubLLM

SAMPLE_DOCUMENT = (
    "Palm Mind AI is an applied AI company based in Bengaluru.\n\n"
    "The AI/ML internship lasts six months and starts with a two week onboarding sprint.\n\n"
    "Interns work four days a week from the office and one day remotely.\n\n"
    "Candidates should bring a laptop, a government photo id and their college id card.\n\n"
    "The internship stipend is paid on the first working day of every month."
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        app_name="Palm Mind RAG Backend (test)",
        environment="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        qdrant_local_path=str(tmp_path / "qdrant"),
        openai_api_key="test-key",
        embedding_dimensions=64,
        embedding_batch_size=8,
        default_chunk_size=200,
        default_chunk_overlap=20,
        rag_top_k=3,
        rag_score_threshold=0.0,
    )


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimensions=64)


@pytest.fixture
def llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
async def fake_redis() -> AsyncIterator[Redis]:
    client: Redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    yield client
    await client.aclose()


async def _build_test_container(
    settings: Settings,
    *,
    embedder: EmbeddingProvider,
    llm: LLMClient,
    redis_client: Redis,
) -> Container:
    """Same as build_container, but with fake providers."""
    engine = create_engine(settings.database_url)
    await create_schema(engine)
    session_factory = create_session_factory(engine)

    vector_store = QdrantVectorStore(
        collection=settings.qdrant_collection,
        url=None,
        api_key=None,
        local_path=settings.qdrant_local_path,
    )
    await vector_store.ensure_collection(settings.embedding_dimensions)

    memory = RedisChatMemory(
        redis_client,
        ttl_seconds=settings.memory_ttl_seconds,
        max_turns=settings.memory_max_turns,
    )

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


@pytest.fixture
async def client(
    settings: Settings,
    embedder: HashingEmbedder,
    llm: StubLLM,
    fake_redis: Redis,
) -> AsyncIterator[AsyncClient]:
    builder = partial(_build_test_container, embedder=embedder, llm=llm, redis_client=fake_redis)
    app = create_app(settings, builder=builder)
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as http_client:
            yield http_client


@pytest.fixture
def sample_document() -> bytes:
    return SAMPLE_DOCUMENT.encode()
