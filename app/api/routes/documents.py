from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from app.api.deps import ContainerDep
from app.core.enums import ChunkingStrategy
from app.core.exceptions import DocumentTooLargeError
from app.schemas.documents import (
    DocumentChunkListResponse,
    DocumentListResponse,
    DocumentRead,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=DocumentRead,
    summary="Upload and ingest a document",
)
async def upload_document(
    container: ContainerDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt document")],
    chunking_strategy: Annotated[
        ChunkingStrategy,
        Form(description="fixed = character windows, recursive = paragraphs, lines and words"),
    ] = ChunkingStrategy.RECURSIVE,
    chunk_size: Annotated[int | None, Form(ge=100, le=8000)] = None,
    chunk_overlap: Annotated[int | None, Form(ge=0, le=2000)] = None,
) -> DocumentRead:
    max_bytes = container.settings.max_upload_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    await file.close()
    if len(data) > max_bytes:
        raise DocumentTooLargeError(
            f"File exceeds the {container.settings.max_upload_mb} MB upload limit."
        )

    return await container.ingestion.ingest(
        filename=file.filename or "upload.txt",
        content_type=file.content_type,
        data=data,
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@router.get("", response_model=DocumentListResponse, summary="List ingested documents")
async def list_documents(
    container: ContainerDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    items, total = await container.ingestion.list_documents(limit=limit, offset=offset)
    return DocumentListResponse(items=items, total=total, limit=limit, offset=offset)


@router.get("/{document_id}", response_model=DocumentRead, summary="Get document metadata")
async def get_document(document_id: str, container: ContainerDep) -> DocumentRead:
    return await container.ingestion.get(document_id)


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunkListResponse,
    summary="Inspect the stored chunks for a document",
)
async def list_document_chunks(
    document_id: str, container: ContainerDep
) -> DocumentChunkListResponse:
    chunks = await container.ingestion.chunks(document_id)
    return DocumentChunkListResponse(items=chunks, total=len(chunks))


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document, its chunks and its vectors",
)
async def delete_document(document_id: str, container: ContainerDep) -> Response:
    await container.ingestion.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
