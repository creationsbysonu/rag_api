from __future__ import annotations

from datetime import UTC, datetime, timedelta

from httpx import AsyncClient

from tests.fakes import StubLLM, booking_responder

API = "/api/v1"


async def _ingest(client: AsyncClient, content: bytes, filename: str = "handbook.txt") -> str:
    response = await client.post(
        f"{API}/documents", files={"file": (filename, content, "text/plain")}
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def test_chat_answers_with_retrieved_sources(
    client: AsyncClient, sample_document: bytes
) -> None:
    document_id = await _ingest(client, sample_document)

    response = await client.post(
        f"{API}/chat", json={"message": "How long does the internship last?"}
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["conversation_id"]
    assert body["answer"]
    assert body["sources"], "expected at least one retrieved chunk"
    assert body["sources"][0]["document_id"] == document_id
    assert body["sources"][0]["filename"] == "handbook.txt"
    assert body["booking"] is None
    assert body["latency_ms"] >= 0


async def test_multi_turn_chat_uses_redis_memory(
    client: AsyncClient, sample_document: bytes, llm: StubLLM
) -> None:
    await _ingest(client, sample_document)

    first = await client.post(f"{API}/chat", json={"message": "How long is the internship?"})
    conversation_id = first.json()["conversation_id"]

    second = await client.post(
        f"{API}/chat",
        json={
            "conversation_id": conversation_id,
            "message": "And how many days per week do interns work?",
        },
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conversation_id

    history = await client.get(f"{API}/chat/{conversation_id}/history")
    messages = history.json()["messages"]
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[0]["content"] == "How long is the internship?"

    # The second LLM call must contain the earlier turns.
    second_prompt = llm.calls[-1]["messages"]
    roles_and_text = [(message["role"], message.get("content")) for message in second_prompt]
    assert ("user", "How long is the internship?") in roles_and_text
    assert any(role == "assistant" and content for role, content in roles_and_text)


async def test_chat_respects_document_filter(client: AsyncClient, sample_document: bytes) -> None:
    handbook_id = await _ingest(client, sample_document, "handbook.txt")
    other_id = await _ingest(
        client,
        b"The cafeteria serves filter coffee and masala dosa every morning.",
        "cafeteria.txt",
    )

    response = await client.post(
        f"{API}/chat",
        json={"message": "What does the cafeteria serve?", "document_ids": [other_id]},
    )

    assert response.status_code == 200
    sources = response.json()["sources"]
    assert sources
    assert {source["document_id"] for source in sources} == {other_id}
    assert handbook_id not in {source["document_id"] for source in sources}


async def test_chat_books_an_interview(client: AsyncClient, llm: StubLLM) -> None:
    expected_date = (datetime.now(UTC).date() + timedelta(days=3)).isoformat()
    llm.responder = booking_responder(
        name="Priya Sharma", email="priya@example.com", offset_days=3, at="10:30"
    )

    response = await client.post(
        f"{API}/chat",
        json={
            "message": (
                "I'd like to book an interview for Priya Sharma, priya@example.com, "
                f"on {expected_date} at 10:30 IST."
            )
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["booking"] is not None
    assert body["booking"]["email"] == "priya@example.com"
    assert body["booking"]["interview_date"] == expected_date
    assert body["booking"]["interview_time"] == "10:30:00"

    bookings = await client.get(f"{API}/bookings")
    assert bookings.json()["total"] == 1
    stored = bookings.json()["items"][0]
    assert stored["id"] == body["booking"]["id"]
    assert stored["conversation_id"] == body["conversation_id"]

    # A second identical request must not create a duplicate booking.
    repeated = await client.post(
        f"{API}/chat",
        json={"conversation_id": body["conversation_id"], "message": "Book it again please."},
    )
    assert repeated.status_code == 200
    assert repeated.json()["booking"] is None
    assert (await client.get(f"{API}/bookings")).json()["total"] == 1


async def test_booking_is_reachable_via_rest(client: AsyncClient, llm: StubLLM) -> None:
    llm.responder = booking_responder(name="Arun Rao", email="arun@example.com", offset_days=5)
    chat = await client.post(f"{API}/chat", json={"message": "Please book my interview."})
    booking_id = chat.json()["booking"]["id"]

    response = await client.get(f"{API}/bookings/{booking_id}")

    assert response.status_code == 200
    assert response.json()["name"] == "Arun Rao"


async def test_validation_errors_use_error_envelope(client: AsyncClient) -> None:
    response = await client.post(f"{API}/chat", json={"message": ""})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


async def test_reset_conversation_clears_memory(
    client: AsyncClient, sample_document: bytes
) -> None:
    await _ingest(client, sample_document)
    chat = await client.post(f"{API}/chat", json={"message": "What is the stipend policy?"})
    conversation_id = chat.json()["conversation_id"]

    reset = await client.delete(f"{API}/chat/{conversation_id}")
    assert reset.status_code == 200
    assert reset.json()["cleared"] is True

    history = await client.get(f"{API}/chat/{conversation_id}/history")
    assert history.json()["messages"] == []


async def test_health_endpoint(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["components"] == {"database": True, "vector_store": True, "redis": True}


async def test_openapi_documents_both_apis(client: AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()
    paths = set(schema["paths"])

    assert "/api/v1/documents" in paths
    assert "/api/v1/chat" in paths
    assert "/api/v1/bookings" in paths


def test_booking_payload_rejects_past_dates() -> None:
    from pydantic import ValidationError

    from app.schemas.bookings import BookingCreate

    try:
        BookingCreate(
            name="Past Person",
            email="past@example.com",
            interview_date=(datetime.now(UTC).date() - timedelta(days=1)).isoformat(),
            interview_time="09:00",
        )
    except ValidationError as exc:
        assert "interview_date" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("past interview dates must be rejected")
