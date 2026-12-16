from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.core.enums import ChunkingStrategy
from app.core.exceptions import ValidationFailed

MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 8000


class TextChunker(Protocol):
    def split(self, text: str) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class FixedSizeChunker:
    """Cuts fixed-size character windows, moved to the nearest space so words stay whole."""

    chunk_size: int
    overlap: int

    def __post_init__(self) -> None:
        _validate(self.chunk_size, self.overlap)

    def split(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []

        chunks: list[str] = []
        start = 0
        length = len(cleaned)
        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                boundary = cleaned.rfind(" ", start + self.chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= length:
                break
            start = max(end - self.overlap, start + 1)
        return chunks


@dataclass(frozen=True, slots=True)
class RecursiveChunker:
    """Splits on paragraphs, lines, sentences and words, then merges pieces up to chunk_size."""

    chunk_size: int
    overlap: int
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def __post_init__(self) -> None:
        _validate(self.chunk_size, self.overlap)

    def split(self, text: str) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        return [chunk for chunk in self._split(cleaned, self.separators) if chunk.strip()]

    def _split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        separator = separators[0]
        remaining = separators[1:]

        if separator == "":
            pieces = [
                text[index : index + self.chunk_size]
                for index in range(0, len(text), self.chunk_size)
            ]
        else:
            pieces = []
            for part in text.split(separator):
                if not part.strip():
                    continue
                if len(part) <= self.chunk_size:
                    pieces.append(part + separator)
                else:
                    pieces.extend(self._split(part, remaining))

        return self._merge(pieces)

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            if not piece.strip():
                continue
            if current and len(current) + len(piece) > self.chunk_size:
                chunks.append(current.strip())
                current = self._overlap_tail(current) + piece
            else:
                current += piece
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def _overlap_tail(self, current: str) -> str:
        if self.overlap <= 0:
            return ""
        tail = current[-self.overlap :]
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
        return tail


def _validate(chunk_size: int, overlap: int) -> None:
    if not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:
        raise ValidationFailed(
            f"chunk_size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} characters"
        )
    if overlap < 0:
        raise ValidationFailed("chunk_overlap must be zero or greater")
    if overlap >= chunk_size:
        raise ValidationFailed("chunk_overlap must be smaller than chunk_size")


def build_chunker(strategy: ChunkingStrategy, chunk_size: int, overlap: int) -> TextChunker:
    if strategy is ChunkingStrategy.FIXED:
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    return RecursiveChunker(chunk_size=chunk_size, overlap=overlap)


def normalise_whitespace(text: str) -> str:
    """Tidy whitespace but keep paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()
