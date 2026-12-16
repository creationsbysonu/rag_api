from __future__ import annotations

from httpx import AsyncClient

from tests.fakes import make_pdf

API = "/api/v1/documents"


async def test_upload_txt_with_fixed_chunking(client: AsyncClient, sample_document: bytes) -> None:
    response = await client.post(
        API,
        files={"file": ("handbook.txt", sample_document, "text/plain")},
        data={"chunking_strategy": "fixed", "chunk_size": "150", "chunk_overlap": "20"},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert body["chunking_strategy"] == "fixed"
    assert body["chunk_size"] == 150
    assert body["chunk_overlap"] == 20
    assert body["chunk_count"] > 1
    assert body["error"] is None

    chunks = await client.get(f"{API}/{body['id']}/chunks")
    assert chunks.status_code == 200
    assert chunks.json()["total"] == body["chunk_count"]
    assert all(chunk["id"] for chunk in chunks.json()["items"])


async def test_upload_pdf_with_recursive_chunking(client: AsyncClient) -> None:
    pdf = make_pdf("Palm Mind AI internship lasts six months and starts in January.")
    response = await client.post(
        API,
        files={"file": ("offer.pdf", pdf, "application/pdf")},
        data={"chunking_strategy": "recursive"},
    )

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["status"] == "ready"
    assert body["content_type"] == "application/pdf"
    assert body["chunking_strategy"] == "recursive"
    assert body["chunk_count"] >= 1


async def test_list_and_get_documents(client: AsyncClient, sample_document: bytes) -> None:
    created = await client.post(API, files={"file": ("policy.txt", sample_document, "text/plain")})
    document_id = created.json()["id"]

    listed = await client.get(API, params={"limit": 10, "offset": 0})
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == document_id

    fetched = await client.get(f"{API}/{document_id}")
    assert fetched.status_code == 200
    assert fetched.json()["filename"] == "policy.txt"


async def test_rejects_unsupported_file(client: AsyncClient) -> None:
    response = await client.post(API, files={"file": ("notes.md", b"# hello", "text/markdown")})

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_document"


async def test_rejects_empty_file(client: AsyncClient) -> None:
    response = await client.post(API, files={"file": ("empty.txt", b"", "text/plain")})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"


async def test_rejects_overlap_larger_than_chunk_size(
    client: AsyncClient, sample_document: bytes
) -> None:
    response = await client.post(
        API,
        files={"file": ("policy.txt", sample_document, "text/plain")},
        data={"chunk_size": "200", "chunk_overlap": "200"},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


async def test_delete_document_removes_it(client: AsyncClient, sample_document: bytes) -> None:
    created = await client.post(API, files={"file": ("policy.txt", sample_document, "text/plain")})
    document_id = created.json()["id"]

    deleted = await client.delete(f"{API}/{document_id}")
    assert deleted.status_code == 204

    missing = await client.get(f"{API}/{document_id}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
