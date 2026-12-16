from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Base error that is returned as an HTTP error response."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        details: Any | None = None,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class ValidationFailed(AppError):
    status_code = 422
    code = "validation_failed"


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class UnsupportedDocumentError(AppError):
    status_code = 415
    code = "unsupported_document"


class DocumentTooLargeError(AppError):
    status_code = 413
    code = "document_too_large"


class EmptyDocumentError(AppError):
    status_code = 422
    code = "empty_document"


class ExternalServiceError(AppError):
    status_code = 502
    code = "external_service_error"
