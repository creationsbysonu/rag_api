from __future__ import annotations

from sqlalchemy.exc import IntegrityError

from app.core.exceptions import ConflictError
from app.core.logging import get_logger
from app.repositories.bookings import BookingRepository
from app.schemas.bookings import BookingCreate, BookingRead

logger = get_logger(__name__)


class BookingService:
    """Creates interview bookings and rejects duplicate slots."""

    def __init__(self, bookings: BookingRepository) -> None:
        self._bookings = bookings

    async def create(self, payload: BookingCreate, conversation_id: str | None) -> BookingRead:
        existing = await self._bookings.find_conflicting_slot(payload)
        if existing is not None:
            raise ConflictError(
                "An interview is already booked for this email at the requested date and time.",
                details={"booking_id": existing.id},
            )

        try:
            booking = await self._bookings.create(payload, conversation_id)
        except IntegrityError as exc:
            raise ConflictError(
                "An interview is already booked for this email at the requested date and time."
            ) from exc

        logger.info("Interview booked: id=%s date=%s", booking.id, booking.interview_date)
        return BookingRead.model_validate(booking)

    async def get(self, booking_id: str) -> BookingRead | None:
        booking = await self._bookings.get(booking_id)
        return BookingRead.model_validate(booking) if booking else None

    async def list_bookings(self, *, limit: int, offset: int) -> tuple[list[BookingRead], int]:
        bookings, total = await self._bookings.list_bookings(limit=limit, offset=offset)
        return [BookingRead.model_validate(booking) for booking in bookings], total
