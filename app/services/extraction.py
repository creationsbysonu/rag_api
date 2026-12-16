from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from app.core.exceptions import EmptyDocumentError, UnsupportedDocumentError, ValidationFailed
from app.services.chunking import normalise_whitespace

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


def detect_extension(filename: str) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedDocumentError(
            f"Unsupported file type '{extension or 'unknown'}'. Supported types: {supported}."
        )
    return extension


def extract_text(*, filename: str, content: bytes) -> str:
    """Extract plain text from a .pdf or .txt file."""
    if not content:
        raise EmptyDocumentError("The uploaded file is empty.")

    extension = detect_extension(filename)
    text = _extract_pdf(content) if extension == ".pdf" else _extract_txt(content)

    cleaned = normalise_whitespace(text)
    if not cleaned:
        raise EmptyDocumentError(
            "No text could be extracted from the document. Scanned PDFs need OCR before ingestion."
        )
    return cleaned


def _extract_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise ValidationFailed("Encrypted PDFs are not supported.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except ValidationFailed:
        raise
    except Exception as exc:  # pypdf raises many exception types
        raise ValidationFailed(f"Could not read the PDF: {exc}") from exc


def _extract_txt(content: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1", errors="replace")
