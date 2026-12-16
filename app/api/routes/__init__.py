from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import bookings, chat, documents

api_router = APIRouter()
api_router.include_router(documents.router)
api_router.include_router(chat.router)
api_router.include_router(bookings.router)

__all__ = ["api_router"]
