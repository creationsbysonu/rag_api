from __future__ import annotations

import pytest

from app.core.enums import ChunkingStrategy
from app.core.exceptions import ValidationFailed
from app.services.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    build_chunker,
    normalise_whitespace,
)


def test_fixed_chunker_windows_with_overlap() -> None:
    text = "abcdefghij" * 50  # 500 unbroken characters
    chunks = FixedSizeChunker(chunk_size=100, overlap=20).split(text)

    # Windows of 100 characters advance by (100 - 20) = 80.
    assert len(chunks) == 6
    assert all(len(chunk) <= 100 for chunk in chunks)
    # Each window starts 80 characters after the previous one.
    assert chunks[1].startswith(chunks[0][-20:])


def test_fixed_chunker_does_not_cut_words_when_it_can_avoid_it() -> None:
    text = "Palm Mind AI builds retrieval augmented generation services for enterprises. " * 10
    chunks = FixedSizeChunker(chunk_size=120, overlap=20).split(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert all(chunk in text for chunk in chunks)


def test_recursive_chunker_prefers_paragraph_boundaries() -> None:
    paragraphs = [f"Paragraph {index}. " + "word " * 25 for index in range(6)]
    text = "\n\n".join(paragraphs)

    chunks = RecursiveChunker(chunk_size=250, overlap=40).split(text)

    assert len(chunks) > 2
    assert all(len(chunk) <= 290 for chunk in chunks)
    # No chunk should start in the middle of the first paragraph's opening words.
    assert any(chunk.startswith("Paragraph 0.") for chunk in chunks)


def test_recursive_chunker_hard_splits_unbroken_text() -> None:
    text = "x" * 1000
    chunks = RecursiveChunker(chunk_size=200, overlap=0).split(text)

    assert len(chunks) == 5
    assert all(len(chunk) == 200 for chunk in chunks)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(99, 0), (8001, 0), (200, 200), (200, -1)],
)
def test_invalid_chunk_configuration_is_rejected(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValidationFailed):
        FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)


def test_build_chunker_selects_strategy() -> None:
    fixed = build_chunker(ChunkingStrategy.FIXED, 300, 30)
    recursive = build_chunker(ChunkingStrategy.RECURSIVE, 300, 30)

    assert isinstance(fixed, FixedSizeChunker)
    assert isinstance(recursive, RecursiveChunker)


def test_blank_text_produces_no_chunks() -> None:
    assert FixedSizeChunker(200, 20).split("   \n\n  ") == []
    assert RecursiveChunker(200, 20).split("   \n\n  ") == []


def test_normalise_whitespace() -> None:
    raw = "Line one   with   spaces\r\n\r\n\r\n\r\nLine two\t."
    assert normalise_whitespace(raw) == "Line one with spaces\n\nLine two ."
