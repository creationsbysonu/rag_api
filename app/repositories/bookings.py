from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Booking
from app.schemas.bookings import BookingCreate


class BookingRepository:
    """SQL queries for interview bookings."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def create(self, payload: BookingCreate, conversation_id: str | None) -> Booking:
        async with self._session_factory() as session:
            booking = Booking(
                conversation_id=conversation_id,
                name=payload.name,
                email=payload.email,
                interview_date=payload.interview_date,
                interview_time=payload.interview_time,
                timezone=payload.timezone,
                notes=payload.notes,
            )
            session.add(booking)
            await session.commit()
            await session.refresh(booking)
            return booking

    async def get(self, booking_id: str) -> Booking | None:
        async with self._session_factory() as session:
            return await session.get(Booking, booking_id)

    async def find_conflicting_slot(self, payload: BookingCreate) -> Booking | None:
        async with self._session_factory() as session:
            result = await session.scalars(
                select(Booking).where(
                    Booking.email == payload.email,
                    Booking.interview_date == payload.interview_date,
                    Booking.interview_time == payload.interview_time,
                )
            )
            return result.first()

    async def list_bookings(self, *, limit: int, offset: int) -> tuple[list[Booking], int]:
        async with self._session_factory() as session:
            total = await session.scalar(select(func.count()).select_from(Booking)) or 0
            result = await session.scalars(
                select(Booking)
                .order_by(Booking.interview_date.desc(), Booking.interview_time.desc())
                .limit(limit)
                .offset(offset)
            )
            return list(result), int(total)
