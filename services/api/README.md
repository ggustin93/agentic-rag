# API service (FastAPI)

HTTP layer of Agentic RAG. It wraps the PydanticAI agents from `packages/core` and
exposes them as a streaming chat endpoint plus a few supporting routes. Routers are mounted under
`/api/v1`, except `GET /health` and `GET /`.

## Run

From the repository root, after `make install` and `cp .env.example .env` (see the root
[README](../../README.md) for the database setup):

```bash
make run-backend      # uvicorn app.main:app --reload --port 8000
# or both servers:
make run
```

- Interactive docs: http://localhost:8000/docs (ReDoc: `/redoc`)
- Liveness: http://localhost:8000/health

At startup the app creates one Supabase REST client, one embedder and the default `rag`
agent, and (only when `RERANKER_ENABLED=true`; it is off by default) warms up the reranker model.
The first start with the FlashRank reranker enabled downloads its model.

## Environment variables

The service reads the repository-root `.env`. Required: `SUPABASE_URL`,
`SUPABASE_SERVICE_KEY`, `OPENAI_API_KEY`. Everything else is optional and documented, with
defaults, in [`.env.example`](../../.env.example) and `packages/config/__init__.py`.
`CORS_ORIGINS` controls which browser origins may call the API.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/chat/stream` | Chat, streamed as Server-Sent Events |
| DELETE | `/api/v1/chat/sessions/{session_id}` | Clear server-side session state |
| GET | `/api/v1/agents` | List agents |
| GET | `/api/v1/agents/current` | Current agent |
| POST | `/api/v1/agents/switch/{agent_id}` | Switch agent |
| GET | `/api/v1/documents/{file_path}` | Serve a file found under `data/raw/` or `data/processed/` |
| GET | `/api/v1/system/config` | Active LLM, embedding, chunking and search settings |
| GET | `/api/v1/system/models` | Models offered in the UI |
| GET / PATCH / DELETE | `/api/v1/system/agents[/{agent_id}/config]` | Read, override, reset per-agent model/temperature |
| GET | `/api/v1/system/documents`, `/api/v1/system/sources` | Indexed documents and sources |
| GET | `/api/v1/health/liveness`, `/readiness`, `/detailed` | Health probes |
| GET / POST | `/api/v1/health/cache`, `/api/v1/health/cache/clear` | In-memory cache stats / reset |
| GET | `/health` | Legacy health check (used by the dev script and Docker) |

`POST /api/v1/chat/stream` takes `{"message": "...", "session_id": "...", "model": "..."}`
(`session_id` and `model` optional). Start the message with `@weather` or `@rag` to pick an
agent. The response is `text/event-stream` with these events: `token`, `sources`,
`tool_call`, `agent_used`, `confidence_warning`, `done`, `error`. Every stream ends with
either `done` or `error`.

## Structure

```
services/api/app/
├── main.py                 # App factory, lifespan (shared clients/agents), CORS, routers
├── api/
│   ├── chat.py             # /chat: SSE stream, session reset
│   ├── agents.py           # /agents
│   ├── documents.py        # /documents (path-traversal safe file serving)
│   ├── system.py           # /system
│   └── health.py           # /health
├── core/rag_wrapper.py     # Runs the agent, converts its output to stream events, sessions, cache
└── middleware/performance.py   # Timing header + slow-request logging
```

## Tests

```bash
make test-backend                                   # all backend unit tests
.venv/bin/python -m pytest tests/unit/services -v   # this service only
make test-integration                               # needs live Supabase/OpenAI credentials
```
