from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.enums import BookingStatus


class BookingCreate(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: str = Field(min_length=5, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    interview_date: date
    interview_time: time
    timezone: str = Field(default="UTC", max_length=64)
    notes: str | None = Field(default=None, max_length=1000)

    @field_validator("name", "email", "timezone", mode="before")
    @classmethod
    def _strip_strings(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("email", mode="after")
    @classmethod
    def _normalise_email(cls, value: str) -> str:
        return value.lower()

    @field_validator("interview_time", mode="before")
    @classmethod
    def _parse_time(cls, value: Any) -> Any:
        """Also accept times like '10:00 AM'."""
        if isinstance(value, str):
            raw = value.strip()
            for fmt in ("%I:%M %p", "%I:%M%p", "%H:%M", "%H:%M:%S"):
                try:
                    return datetime.strptime(raw, fmt).time()
                except ValueError:
                    continue
        return value

    @field_validator("interview_date")
    @classmethod
    def _not_in_the_past(cls, value: date) -> date:
        if value < datetime.now(UTC).date():
            raise ValueError("interview_date must be today or in the future")
        return value


class BookingRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str | None
    name: str
    email: str
    interview_date: date
    interview_time: time
    timezone: str
    notes: str | None
    status: BookingStatus
    created_at: datetime


class BookingListResponse(BaseModel):
    items: list[BookingRead]
    total: int
    limit: int
    offset: int
