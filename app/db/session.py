from __future__ import annotations

from pathlib import Path

from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.base import Base


def create_engine(database_url: str) -> AsyncEngine:
    """Create the async SQL engine and make the local data folder if needed."""
    if database_url.startswith("sqlite"):
        _prepare_sqlite_path(database_url)

    engine = create_async_engine(database_url, pool_pre_ping=True, future=True)

    if database_url.startswith("sqlite"):
        # SQLite needs this to enforce foreign keys.
        @event.listens_for(engine.sync_engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection: object, _: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def _prepare_sqlite_path(database_url: str) -> None:
    path_part = database_url.split("///", 1)[-1]
    if not path_part or path_part == ":memory:":
        return
    Path(path_part).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def create_schema(engine: AsyncEngine) -> None:
    """Create tables on startup."""
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


async def ping_database(engine: AsyncEngine) -> bool:
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
