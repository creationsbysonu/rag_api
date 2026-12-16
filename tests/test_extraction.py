from __future__ import annotations

import pytest

from app.core.exceptions import (
    EmptyDocumentError,
    UnsupportedDocumentError,
    ValidationFailed,
)
from app.services.extraction import extract_text
from tests.fakes import make_pdf


def test_extracts_text_from_txt() -> None:
    text = extract_text(filename="notes.txt", content=b"Hello Palm Mind.\n\nSecond line.")

    assert text == "Hello Palm Mind.\n\nSecond line."


def test_extracts_text_from_pdf() -> None:
    text = extract_text(
        filename="handbook.pdf",
        content=make_pdf("Palm Mind AI internship lasts six months."),
    )

    assert "internship lasts six months" in text


def test_falls_back_to_cp1252_for_non_utf8_text() -> None:
    text = extract_text(filename="latin.txt", content="café — résumé".encode("cp1252"))

    assert "café" in text


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(UnsupportedDocumentError):
        extract_text(filename="notes.md", content=b"# heading")


def test_rejects_empty_payload() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text(filename="empty.txt", content=b"")


def test_rejects_blank_document() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text(filename="blank.txt", content=b"   \n\t  ")


def test_rejects_broken_pdf() -> None:
    with pytest.raises(ValidationFailed):
        extract_text(filename="broken.pdf", content=b"not a pdf at all")
