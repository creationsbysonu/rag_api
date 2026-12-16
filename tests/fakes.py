from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from app.services.llm import LLMCompletion, Message, ToolCall


class HashingEmbedder:
    """Deterministic bag-of-words embedding, good enough for retrieval tests."""

    def __init__(self, dimensions: int = 64) -> None:
        self.dimensions = dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    async def aclose(self) -> None:
        return None

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).hexdigest()
            vector[int(digest, 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


Responder = Callable[[Sequence[Message], Sequence[Message] | None], LLMCompletion]


class StubLLM:
    """Scriptable LLM client; records every prompt it receives."""

    def __init__(self, responder: Responder | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.responder: Responder = responder or self._default_responder

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[Message] | None = None,
        temperature: float | None = None,
    ) -> LLMCompletion:
        self.calls.append({"messages": [dict(message) for message in messages], "tools": tools})
        return self.responder(messages, tools)

    async def aclose(self) -> None:
        return None

    @staticmethod
    def _default_responder(
        messages: Sequence[Message], tools: Sequence[Message] | None
    ) -> LLMCompletion:
        return LLMCompletion(
            content="According to the indexed documents, the internship lasts six months [1]."
        )


def booking_responder(
    *, name: str, email: str, offset_days: int = 3, at: str = "10:30"
) -> Responder:
    """Books a slot on the first call, then summarises after the tool result."""
    interview_date = (datetime.now(UTC).date() + timedelta(days=offset_days)).isoformat()

    def responder(messages: Sequence[Message], tools: Sequence[Message] | None) -> LLMCompletion:
        if any(message.get("role") == "tool" for message in messages):
            return LLMCompletion(
                content=f"Your interview is confirmed for {interview_date} at {at}."
            )
        return LLMCompletion(
            content="",
            tool_calls=(
                ToolCall(
                    id="call_booking_1",
                    name="book_interview",
                    arguments=json.dumps(
                        {
                            "name": name,
                            "email": email,
                            "interview_date": interview_date,
                            "interview_time": at,
                            "timezone": "Asia/Kolkata",
                        }
                    ),
                ),
            ),
        )

    return responder


def make_pdf(text: str) -> bytes:
    """Build a tiny single-page PDF with a real xref table."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>"
        ),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_position = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_position}\n%%EOF\n"
    ).encode()
    return bytes(out)
