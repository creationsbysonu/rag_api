from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ContainerDep
from app.core.exceptions import NotFoundError
from app.schemas.bookings import BookingListResponse, BookingRead

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.get("", response_model=BookingListResponse, summary="List interview bookings")
async def list_bookings(
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> BookingListResponse:
    items, total = await container.booking.list_bookings(limit=limit, offset=offset)
    return BookingListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/{booking_id}", response_model=BookingRead, summary="Get one interview booking")
async def get_booking(booking_id: str, container: ContainerDep) -> BookingRead:
    booking = await container.booking.get(booking_id)
    if booking is None:
        raise NotFoundError(f"Booking '{booking_id}' was not found.")
    return booking
