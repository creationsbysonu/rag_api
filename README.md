# Palm Mind AI - RAG Backend

Small FastAPI backend for the Palm Mind AI AI/ML task. It has two parts:

1. **Document ingestion** - upload a PDF or TXT file, split it into chunks, make embeddings, store the vectors in Qdrant and the metadata in SQL.
2. **Chat** - ask questions over the uploaded documents. Answers use Redis memory for follow-up questions and show their sources. The assistant can also book an interview when all details are given.

There is no FAISS, no Chroma, no UI and no LangChain `RetrievalQAChain`. The retrieval and prompt flow is written directly in `app/services/rag.py`.

## Stack

- FastAPI + Pydantic v2
- Qdrant for the vector store
- SQLAlchemy async + SQLite for document, chunk and booking metadata
- Redis for conversation memory
- OpenAI-compatible API for the LLM and embeddings (works with OpenAI or Gemini)

## Run it

You need Python 3.11+, `uv`, and Docker.

```bash
# install dependencies
uv sync --extra dev

# start Qdrant and Redis
docker compose up -d qdrant redis

# create your config
cp .env.example .env
# open .env and set OPENAI_API_KEY

# start the API
uv run uvicorn app.main:app --reload
```

The API starts at <http://localhost:8000>. Interactive docs are at <http://localhost:8000/docs>, and health is at <http://localhost:8000/healthz>.

### Using Gemini

Any OpenAI-compatible endpoint works. For Gemini, set these values in `.env`:

```env
OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=gemini-embedding-001
EMBEDDING_DIMENSIONS=1536
```

Note: Gemini's free tier limits embeddings to 100 items per minute. Large PDFs can take a few minutes to upload; the code retries with the wait time Gemini gives.

If you do not want to run Redis with Docker, point `REDIS_URL` at any local Redis. Without Docker for Qdrant, set `QDRANT_LOCAL_PATH=./data/qdrant`.

## API

Base path: `/api/v1`

| Method | Path | What it does |
| ------ | ---- | ------------ |
| `POST` | `/documents` | Upload a PDF/TXT and start ingestion |
| `GET` | `/documents` | List documents |
| `GET` | `/documents/{id}` | Get one document |
| `GET` | `/documents/{id}/chunks` | See the stored chunks |
| `DELETE` | `/documents/{id}` | Delete a document, its chunks and vectors |
| `POST` | `/chat` | Ask a question |
| `GET` | `/chat/{conversation_id}/history` | Read the chat memory |
| `DELETE` | `/chat/{conversation_id}` | Clear the chat memory |
| `GET` | `/bookings` | List interview bookings |
| `GET` | `/bookings/{id}` | Get one booking |

### Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@examples/palmmind_faq.txt" \
  -F "chunking_strategy=recursive" \
  -F "chunk_size=800" \
  -F "chunk_overlap=120"
```

`chunking_strategy` is either:

- `fixed` - cut every `chunk_size` characters with `chunk_overlap` overlap, moved to the nearest space so words are not split.
- `recursive` (default) - try paragraph, line, sentence and word breaks first, then merge small pieces up to `chunk_size` with overlap.

The response is the document with `status: "ready"` and `chunk_count`. Unsupported file types return 415, empty files return 422, and files over the size limit return 413. If embedding fails, the document is marked `failed` with the error, and its vectors are removed.

### Chat

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How long does the AI/ML internship last?"}'
```

The response has `conversation_id`, `answer`, `sources`, `booking` and `latency_ms`. Send the same `conversation_id` in the next request to keep the conversation going:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"conversation_id": "YOUR_ID", "message": "And what documents do I need?"}'
```

### Book an interview

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Book an interview for Priya Sharma, priya@example.com, 2026-12-20 at 10:30 IST"}'
```

The LLM calls the `book_interview` tool only when name, email, date and time are present. The details are validated, duplicate slots return a conflict, and the booking is saved in SQL. If something is missing, the assistant asks for it. You can list all bookings at `GET /api/v1/bookings`.

### Errors

All errors use the same shape:

```json
{"error": {"code": "unsupported_document", "message": "Unsupported file type '.md'. Supported types: .pdf, .txt."}}
```

## How a chat turn works

1. Load the recent turns from Redis.
2. Embed the question and search Qdrant for the top matching chunks.
3. Build a prompt with numbered context blocks and the previous turns.
4. Call the LLM with the `book_interview` tool available. Run the tool if requested, then ask the LLM again.
5. Save the turn in Redis and return the answer with sources.

## Project layout

```
app/
  main.py            app setup, request logging, error handlers
  container.py       creates all services at startup
  api/
    routes/          documents, chat, bookings, health
    deps.py          makes the container available to routes
    errors.py        error response handler
  core/              config, enums, exceptions, logging
  db/                SQLAlchemy models and session
  repositories/      SQL queries for documents and bookings
  schemas/           request and response models
  services/
    extraction.py    PDF/TXT text extraction
    chunking.py      fixed and recursive chunkers
    embeddings.py    embedding client with batching and retries
    vector_store.py  Qdrant adapter
    memory.py        Redis chat memory
    llm.py           chat and tool calling
    rag.py           retrieval, prompt and tool loop
    ingestion.py     upload to vectors and SQL
    booking.py       booking checks and saving
    prompts.py       system prompt and booking tool
tests/               pytest tests with fake LLM, embeddings and Redis
examples/            sample FAQ file
```

## Tests and checks

```bash
uv run pytest
uv run ruff check app tests
uv run mypy app
```

The tests use real Qdrant in embedded mode, `fakeredis`, a temporary SQLite database and fake LLM/embedding providers, so they need no API keys or network.
