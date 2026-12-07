# Agentic RAG

Question answering with citations over your own documents, built around an agentic retrieval loop:
the agent searches, judges what came back, and reformulates or decomposes the question and searches
again before it answers. The stack is Next.js, FastAPI, PydanticAI and Supabase pgvector.

**What "agentic" means here.** Retrieval is not a fixed step that runs once before generation. The
language model drives it through tool calls, within a per-turn budget:

1. **Search.** The agent calls `search_knowledge_base` with a query of its own wording. It may skip
   the search when the message needs no documents (a greeting, a question about its capabilities).
2. **Judge.** Each result carries a relevance score and a low-confidence marker. The agent decides
   whether the retrieved passages answer the question.
3. **Rewrite and retry.** When results are weak, or the question has several parts, the agent
   reformulates the query or issues one query per part, up to `MAX_TOOL_CALLS_PER_TURN` calls.
4. **Answer.** The answer cites passages from every search of the turn. Citation numbers are stable
   across searches, and a question the corpus cannot answer is refused, not answered from memory.

This is the grade, rewrite and retry pattern described in the
[LangGraph agentic RAG tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/),
implemented with PydanticAI's native tool loop and usage limits, without a graph framework. The scope
is deliberately narrow: the loop governs retrieval. Which agent answers is chosen by an explicit
`@mention`, not by a planner, and the second shipped agent (weather) exists to show how a tool-using
agent with its own UI is added.

**What is in the repository.**

- Ingestion with Docling: parsing, token-aware chunking, embeddings in Supabase pgvector.
- Hybrid retrieval in SQL: vector search and PostgreSQL full-text search fused with Reciprocal Rank
  Fusion, then a title boost and an optional cross-encoder reranker.
- A FastAPI backend that streams answers, tool calls and sources over Server-Sent Events, and a
  Next.js chat UI that shows each search the agent ran and the passages it cited.
- An evaluation toolkit with a reproducible benchmark on a fictional demo corpus
  ([Evaluation](#evaluation)).

| Multi-step retrieval | Tool-using agent with its own UI |
|---|---|
| ![An answer built from two searches, with both queries and the cited sources shown](assets/screenshots/chat-multi-search.png) | ![Weather agent answer rendered as a custom WeatherCard](assets/screenshots/chat-weather.png) |

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [The retrieval loop](#the-retrieval-loop)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API endpoints](#api-endpoints)
- [Customization](#customization)
- [Evaluation](#evaluation)
- [Testing and CI](#testing-and-ci)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [References](#references)
- [License](#license)

## Features

**Ingestion** (`packages/ingestion`)
- Docling reader for PDF, Word, PowerPoint, Excel, HTML, Markdown, text and audio files.
- Docling `HybridChunker` (token-aware, keeps headings and tables together), with a character-based
  fallback.
- Optional contextual retrieval: an LLM writes a short context line for each chunk before embedding
  (`CONTEXTUAL_RETRIEVAL_ENABLED`, off by default).
- Optional image descriptions for pictures found in documents (OpenAI, Gemini or a local model).
- Embeddings (`text-embedding-3-small`, 1536 dimensions) stored in Supabase pgvector with an HNSW index.
- Optional Crawl4AI web scraper (`scraper` extra) that writes Markdown for ingestion.

**Retrieval** (`packages/core`)
- Hybrid search in SQL (`hybrid_search`): pgvector cosine similarity plus PostgreSQL full-text search,
  combined with Reciprocal Rank Fusion.
- Title boost: documents whose title matches the query keywords are ranked higher.
- LLM query expansion for vocabulary mismatch (on by default).
- Optional cross-encoder reranker, off by default (`RERANKER_ENABLED=true` to opt in): local FlashRank
  backend with a configurable model (`RERANKER_MODEL`); BGE (with an optional Cohere fallback) and Jina
  backends are available.
- Out-of-scope detection: a search whose best relevance score is under a threshold is reported to
  the agent as out of scope, and an answer that cites no passage is shown without sources.
- Semantic cache in pgvector (`SEMANTIC_CACHE_ENABLED`, off by default).

**Agents and API** (`packages/core`, `services/api`)
- Multi-step retrieval loop for the `rag` agent: search, judge, reformulate or decompose, search
  again, capped per turn ([The retrieval loop](#the-retrieval-loop)).
- PydanticAI agents with `@mention` routing: `rag` (knowledge base, default) and `weather` (calls the
  Open-Meteo API, an example of an external-API tool).
- Tool registry (`register_tool`) and agent factory (`create_rag_agent`) to add your own tools and agents.
  The two shipped agents are examples: the same pattern fits other domain agents, such as a
  ticketing-system agent (create, look up and update tickets), a CRM or calendar agent, or any internal
  REST API.
- Generative UI: an agent's tool results can render as its own React component in the chat
  (the weather agent shows a `WeatherCard`), with a generic fallback for every other tool.
- Model routing between a default and a "complex" model (applied when the request uses the agent's
  default model), per-agent model and temperature overrides, and
  OpenAI-compatible providers (OpenAI, Mistral, OpenRouter, Ollama, ...).
- SSE chat stream with events `token`, `sources`, `tool_call`, `agent_used`, `confidence_warning`,
  `done` and `error`.

**Web UI** (`services/web`)
- Streaming chat that consumes the SSE stream with `fetch` and a `ReadableStream` reader.
- Each search of a turn is listed with its query, so the retrieval path of an answer is visible.
- Ranked source citations, and a document viewer (PDF, chunked text) that highlights the passages
  and keywords used for the answer.
- Agent selector and per-agent settings.

**Quality**
- Evaluation framework in `packages/core/evaluation`: IR metrics, keyword metrics, RAGAS-style
  generation metrics and an LLM-as-judge evaluator, with a committed ground truth for the demo corpus.
- Unit tests for Python and TypeScript, CI on GitHub Actions, Ruff and ESLint through pre-commit.

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial", "fontSize": "14px", "lineColor": "#8a94a3", "edgeLabelBackground": "#ffffff", "clusterBkg": "#ffffff", "clusterBorder": "#d5dae1"}, "flowchart": {"curve": "monotoneX", "nodeSpacing": 24, "rankSpacing": 56, "padding": 14, "subGraphTitleMargin": {"top": 8, "bottom": 8}, "htmlLabels": true}}}%%
flowchart LR

    USER(["👤 <b>User</b>"]):::actor

    subgraph APP["APPLICATION"]
        WEB["<b>Web / Chat UI</b><br/><code>Next.js 15</code>"]:::compute
        API["<b>API</b><br/><code>FastAPI</code> · REST + SSE"]:::compute
    end

    subgraph ORCH["ORCHESTRATION"]
        REGISTRY["<b>Agent Registry</b><br/>prompts · tool scopes · model"]:::config
        ROUTER{{"<b>Agent Dispatch</b><br/>@mention or default"}}:::decision
    end

    subgraph AGENTS["AGENTS · PydanticAI"]
        KNOW["📚 <b>RAG Agent</b><br/>answers with citations"]:::agent
        WEATHER["🌤️ <b>Weather Agent</b><br/>external API example"]:::agent
    end

    subgraph TOOLS["SCOPED TOOLS"]
        SEARCH["<b>Knowledge Search</b><br/>hybrid · RRF · title boost · rerank"]:::tool
        WTOOL["<b>Weather Tool</b><br/>Open-Meteo client"]:::tool
    end

    subgraph DATA["KNOWLEDGE &amp; MODELS"]
        INDEX[("<b>Knowledge Index</b><br/><code>PostgreSQL/pgvector</code><br/><code>Supabase</code>")]:::data
        MODELS["<b>Model Providers</b><br/><code>OpenAI-compatible</code><br/>LLM · embeddings"]:::external
    end

    INGEST["<b>Ingestion</b> · offline<br/><code>Docling</code> · <code>Crawl4AI</code> (optional)"]:::offline
    EXT["<b>External API</b><br/><code>Open-Meteo</code>"]:::external

    USER --> WEB --> API --> ROUTER
    REGISTRY -.->|"configures"| AGENTS
    ROUTER ==>|"selects one"| AGENTS

    KNOW <==>|"search · judge · retry"| SEARCH
    WEATHER --> WTOOL

    AGENTS -.->|"LLM calls"| MODELS
    SEARCH -->|"query"| INDEX
    SEARCH -.->|"embed"| MODELS
    WTOOL <-->|"HTTP"| EXT
    INGEST -.->|"index"| INDEX

    classDef actor fill:#f2f4f7,stroke:#5b6472,color:#1f2937,stroke-width:1.5px
    classDef compute fill:#e3ecf6,stroke:#2f5f8a,color:#173b57,stroke-width:1px
    classDef config fill:#ffffff,stroke:#7b4a9e,color:#44235e,stroke-width:1px,stroke-dasharray:5 4
    classDef decision fill:#ffffff,stroke:#7b4a9e,color:#44235e,stroke-width:2px
    classDef agent fill:#f0e9f7,stroke:#7b4a9e,color:#44235e,stroke-width:1.5px
    classDef tool fill:#f2f4f7,stroke:#5b6472,color:#1f2937,stroke-width:1px
    classDef data fill:#e6f0e4,stroke:#4f7a4a,color:#2b4528,stroke-width:1px
    classDef external fill:#f7eedc,stroke:#9a6a2f,color:#5c3d1a,stroke-width:1px
    classDef offline fill:#ffffff,stroke:#5b6472,color:#1f2937,stroke-width:1px,stroke-dasharray:5 4

    style APP fill:#f8fafc,stroke:#c9d6e4,color:#2f5f8a
    style ORCH fill:#fbf9fd,stroke:#d9c9e8,color:#7b4a9e
    style AGENTS fill:#f7f3fb,stroke:#7b4a9e,stroke-width:1.5px,color:#44235e
    style TOOLS fill:#f8fafc,stroke:#d5dae1,color:#475569
    style DATA fill:#f8fafc,stroke:#d5dae1,color:#475569
```

Diagram sources live in `assets/diagrams/`; `architecture-stack.png` is rendered from
`architecture-stack.mmd` with the mermaid-cli declared in the root `package.json`
(`npm ci && npx mmdc -i assets/diagrams/architecture-stack.mmd -o assets/diagrams/architecture-stack.png -w 2400 -b white`).

**Ingestion (offline).** Files are converted to Markdown by Docling, split into chunks, optionally
enriched with LLM context, embedded and stored in `documents` and `chunks` tables.

**Query (runtime).** The API picks an agent from an optional `@mention`. The `rag` agent runs the
retrieval loop described in the next section. Each call to `search_knowledge_base` does the following:

1. Optional query expansion, then the query is embedded.
2. `hybrid_search` runs in Postgres: vector arm and full-text arm, fused with RRF.
3. The top candidates are rescored by the reranker (if enabled).
4. If the best score is under `OUT_OF_SCOPE_THRESHOLD`, the tool tells the agent to refuse.
5. Title boost is applied and the passages are returned to the agent with their citation numbers.

## The retrieval loop

The loop is the model's own tool-calling loop, constrained by the prompt, the tool output and a usage
limit. No orchestration framework is involved.

| Step | Mechanism | Where |
|------|-----------|-------|
| Decide whether to search | The system prompt allows an answer without a search only when no documents are needed | `packages/config/__init__.py`, `config/prompts/system_prompt.txt.example` |
| Judge the results | Every passage is returned with its relevance and a `LOW CONFIDENCE` marker under the confidence threshold | `packages/core/tools/search_knowledge_base.py` |
| Rewrite or decompose | The agent issues a new query, or one query per part of the question; calls in one model turn run in parallel | PydanticAI tool loop |
| Stop | `UsageLimits(tool_calls_limit=MAX_TOOL_CALLS_PER_TURN)`, default 4 | `services/api/app/core/rag_wrapper.py` |
| Cite | Sources accumulate over the turn and are deduplicated by chunk; a chunk keeps the number it first received | `RAGContext.register_source` in `packages/core/types.py` |

When the budget is exhausted, the pending tool calls are dropped and the model is asked once for a
final answer from the passages already retrieved. If it still cannot answer, the turn ends with the
refusal message. The stream never ends on an unhandled error. Every search embeds its own query, and
the `sources` event lists passages in citation order, so `[n]` in the answer is the n-th source.

The behaviour is covered by unit tests that script the model with PydanticAI's `FunctionModel` and run
the real tool and stream wrapper (`tests/unit/services/api/test_agentic_loop.py`,
`tests/unit/packages/core/test_multi_search.py`): one search, no search, re-search after a weak
result, citations across two searches, the budget, and a refusal that hides its sources.

## Quick start

Follow these steps in order. Prerequisites:

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you), Node.js 20+ with npm, `make`
- `psql` (PostgreSQL client)
- A [Supabase](https://supabase.com) project (pgvector is available on Supabase)
- An OpenAI API key

```bash
# 1. Clone and configure
git clone <this-repository-url> rag-assistant
cd rag-assistant
cp .env.example .env
```

Edit `.env` and set the three required variables: `SUPABASE_URL` and `SUPABASE_SERVICE_KEY`
(Supabase dashboard, Project Settings > API) and `OPENAI_API_KEY`. Also set `DATABASE_URL`
(Project Settings > Database > connection string): it is only used by `psql` below and by the
`rag-cli` command, the API and ingestion talk to Supabase over its REST API.

```bash
# 2. Create the database objects. Apply the schema, then every migration in order.
#    WARNING: sql/schema.sql drops and recreates the documents and chunks tables.
export DATABASE_URL="<same value as in .env>"
psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f sql/schema.sql
for f in sql/migrations/*.sql; do psql "$DATABASE_URL" -v ON_ERROR_STOP=1 -f "$f"; done

# 3. Install dependencies (creates .venv with Python 3.11, then runs npm ci for the web app)
make install

# 4. Optional: copy the prompt templates (a minimal built-in prompt is used otherwise)
cp config/prompts/system_prompt.txt.example config/prompts/system_prompt.txt
cp config/prompts/query_expansion.txt.example config/prompts/query_expansion.txt

# 5. Ingest the fictional demo corpus.
#    This deletes any existing documents first; add --no-clean to append instead.
.venv/bin/python -m packages.ingestion.ingest --documents data/examples/output/

# 6. Start the backend (:8000) and the frontend (:3000)
make run
```

Open http://localhost:3000 and ask, for example, "When was NeuralFlow AI founded?". A two-part
question such as "Which enterprise features did ConversePro beta customers ask for, and what MRR
growth is targeted for Q1 2025?" shows the loop: the answer lists the two searches it ran. The API
docs are at http://localhost:8000/docs.

Notes:
- The migrations in `sql/migrations/` (`001` to `007`) are the single source of truth for schema changes
  after `sql/schema.sql`; the search function the API calls only exists once all of them are applied.
- The first ingestion downloads the tokenizer used for chunking, and the first request downloads the
  FlashRank model if the reranker is enabled, so they are slower.
- To ingest your own files, put them in `data/raw/documents/` and run `make ingest`, which asks whether
  to clean the database first and also ingests `data/raw/notes/` and `data/processed/scraped/`.
- Docker: `make docker-build && make docker-up` starts both services from `docker-compose.yml`
  (it reads `.env`; the database must already be set up). The compose file uses the long `env_file`
  syntax with `required: false`, which needs Docker Compose 2.24 or later.
- Other commands: `make help`.

## Configuration

Settings are read from environment variables (`.env` at the repository root) into frozen dataclasses in
`packages/config/__init__.py`. Required variables: `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`,
`OPENAI_API_KEY`. [`.env.example`](.env.example) lists every variable the code reads.
Defaults when a variable is unset:

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_MODEL` | `gpt-5.4-mini` | Chat model. The `rag` agent allows exactly `LLM_MODEL` and `LLM_COMPLEX_MODEL` |
| `LLM_COMPLEX_MODEL` | `gpt-5.4` | Model for queries classified as complex |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model (the schema expects 1536 dimensions) |
| `SEARCH_DEFAULT_LIMIT` | `8` | Chunks retrieved per query |
| `SEARCH_MAX_LIMIT` | `100` | Upper bound for the limit |
| `MAX_TOOL_CALLS_PER_TURN` | `4` | Tool-call budget per agent turn; the agent may re-search or decompose within it |
| `SEARCH_SIMILARITY_THRESHOLD` | `0.30` | Minimum vector similarity, applied in SQL to the vector arm (full-text matches are kept) |
| `OUT_OF_SCOPE_THRESHOLD` | `0.30` | Best score under this: the search is reported as out of scope |
| `FTS_LANGUAGE` | `french` | PostgreSQL text-search configuration of the full-text arm (`english`, `simple`, ...) |
| `MAX_CHUNKS_PER_DOCUMENT` | `5` | Maximum chunks returned per document |
| `RRF_K` | `50` | Reciprocal Rank Fusion constant |
| `TITLE_RERANK_ENABLED` / `TITLE_RERANK_BOOST` | `true` / `0.15` | Title boost |
| `QUERY_EXPANSION_ENABLED` / `QUERY_EXPANSION_MODEL` | `true` / `gpt-5.4-mini` | LLM query expansion |
| `RERANKER_ENABLED` | `false` | Cross-encoder reranking (opt-in) |
| `RERANKER_MODEL` | empty | Model name; empty = the backend default |
| `RERANKER_TYPE` | `flashrank` | `flashrank` (local CPU), `bge` or `jina` |
| `RERANKER_CANDIDATES` / `RERANKER_TOP_K` | `10` / `10` | Candidates reranked / results kept |
| `RERANK_THRESHOLD` | `0.0` | Rerank score filter (0 = keep all) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Characters, used by the fallback chunker |
| `CHUNK_MAX_TOKENS` | `512` | Token bound of the Docling `HybridChunker` |
| `CONTEXTUAL_RETRIEVAL_ENABLED` | `false` | LLM context line per chunk at ingestion |
| `SEMANTIC_CACHE_ENABLED` | `false` | Cache answers by query similarity (threshold `0.94`, TTL 24 h) |
| `IMAGE_DESCRIPTION_BACKEND` | `openai` | `openai`, `gemini`, `granite` or `disabled` |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000` | Allowed browser origins |

The frontend reads one variable, `NEXT_PUBLIC_API_URL` (default `http://localhost:8000/api/v1`).

## API endpoints

All routes are under `/api/v1` except `GET /health`. Interactive docs are at `/docs`.

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/chat/stream` | Chat, streamed as Server-Sent Events |
| DELETE | `/api/v1/chat/sessions/{session_id}` | Clear server-side session state |
| GET | `/api/v1/chat/health` | Chat router health |
| GET | `/api/v1/agents` | List agents |
| GET | `/api/v1/agents/current` | Current agent |
| POST | `/api/v1/agents/switch/{agent_id}` | Switch agent |
| GET | `/api/v1/documents/{file_path}` | Serve a document found under `data/raw/`, `data/processed/` or the demo corpus |
| GET | `/api/v1/system/config` | Active LLM, embedding, chunking and search settings |
| GET | `/api/v1/system/models` | Models offered in the UI |
| GET | `/api/v1/system/agents` | Agents with their effective configuration |
| PATCH, DELETE | `/api/v1/system/agents/{agent_id}/config` | Override or reset an agent's model and temperature |
| GET | `/api/v1/system/documents` | Indexed documents |
| GET | `/api/v1/system/sources` | Indexed sources |
| GET | `/api/v1/health/liveness`, `/readiness`, `/detailed` | Health probes |
| GET, POST | `/api/v1/health/cache`, `/api/v1/health/cache/clear` | In-memory cache statistics and reset |
| GET | `/health` | Legacy health check, used by `make run` and Docker |

Chat request body: `{"message": "...", "session_id": "...", "model": "..."}` (only `message` is
required). Prefix the message with `@weather` or `@rag` to choose an agent.

## Customization

- **Prompts**: copy `config/prompts/*.txt.example` to `config/prompts/*.txt` and edit
  (see `config/prompts/README.md` for the lookup order and environment overrides).
- **Per-agent overrides**: `config/agent_overrides.json` and the `/system/agents` endpoints.
- **Keywords**: `config/stopwords.json` controls keyword extraction for the title boost and UI highlighting.

### Add a tool or a PydanticAI agent

1. **Tool** (optional): write an async function taking `RunContext[RAGContext]`, as in
   `packages/core/tools/weather_tool.py`, and call `register_tool("my_tool", my_tool)` in
   `packages/core/tools/__init__.py`. An agent uses it through `enabled_tools=["my_tool"]`.
2. **Agent**: create `packages/core/agents/my_agent.py`, modelled on `weather_agent.py`:

   ```python
   from packages.core.agents import AgentConfig, register_agent

   register_agent(
       AgentConfig(
           id="my_agent",
           name="My Agent",
           icon="🛠️",
           system_prompt="You are ...",
           enabled_tools=["my_tool"],
           aliases=["mine"],
       )
   )
   ```

   Then import it in `_register_builtin_agents()` in `packages/core/agents/__init__.py`, next to
   `rag_agent` and `weather_agent`: `from packages.core.agents import my_agent  # noqa: F401`.
3. **UI**: add an entry for the same `id` to `AGENT_CONFIG` and `AGENT_LIST`, plus its aliases to
   `AGENT_ALIASES`, in `services/web/src/components/chat/agentConfig.ts`.

If you skip step 3 the backend still serves the agent (`@my_agent ...` works through the API) and the
agent selector lists it (with the emoji from `AgentConfig.icon`), but it has no welcome card, and typing `@my_agent ` in the
chat box shows "Unknown agent" and sends the message to the current agent.

**Custom UI per agent (generative UI).** Every `tool_call` SSE event carries `tool_name`, `tool_args` and
`tool_result` (`services/api/app/api/chat.py`), and `agent_used` says which agent answered. The
frontend stores them on the assistant message (`toolCalls`, `agentUsed` in
`services/web/src/hooks/useChat.ts`). `ToolCallBadge.tsx` has a `toolRenderers` map from tool name
to a React component; tools without one get the generic badge. The weather agent is the worked
example: `get_weather` returns JSON (`location`, `condition`, `unit`, raw Open-Meteo data) and
`WeatherCard.tsx` renders it as a card with current conditions and a 24-hour strip. A ticketing
agent could render a ticket card the same way, a geo agent a map, a booking agent a form. A tool
that drives a structured UI must return a JSON string, since `tool_result` reaches the frontend
as a string; return `null` from the renderer to fall back to the generic badge.

## Evaluation

### Reproducible benchmark on the demo corpus

The repository ships a hand-labelled ground truth for the fictional demo corpus (5 documents, 41
chunks): 39 queries, of which 22 single-fact, 12 multi-hop (the answer is spread over at least two
chunks) and 5 out-of-scope. With Docker, the Supabase CLI and `psql` installed, three commands
measure retrieval on a disposable local database, for about 0.3 USD of OpenAI calls:

```bash
make demo-db        # local Supabase + schema + migrations + ingest data/examples/output/
make eval-demo      # IR metrics + LLM-as-judge -> data/evaluation/eval_demo*.json
make demo-db-stop   # delete the local database
```

Add `make eval-ablation` (no LLM call) to compare the retrieval arms with bootstrap intervals.

**Retrieval**, default settings (similarity threshold 0.30, 8 results, reranker off), 34 in-scope
queries, mean with a 95% bootstrap interval over queries:

| Configuration | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only | 0.94 [0.85, 1.00] | 0.77 [0.65, 0.88] | 0.71 [0.60, 0.82] | 0.80 [0.69, 0.90] |
| full-text-only | 1.00 [1.00, 1.00] | 0.66 [0.53, 0.78] | 0.63 [0.53, 0.72] | 0.81 [0.72, 0.89] |
| **hybrid RRF (default)** | 1.00 [1.00, 1.00] | 0.78 [0.67, 0.88] | 0.74 [0.65, 0.83] | 0.86 [0.78, 0.93] |
| hybrid + reranker (opt-in) | 1.00 [1.00, 1.00] | 0.58 [0.47, 0.69] | 0.60 [0.52, 0.68] | 0.86 [0.78, 0.93] |
| random chunks (chance level) | 0.35 | 0.13 | 0.12 | 0.20 |

With the LLM judge instead of the hand labels, hybrid RRF scores Hit@10 0.97, MRR 0.77, NDCG@10 0.81
(vector-only: 0.94, 0.73, 0.77).

How to read these numbers:

- **Hybrid and vector-only are not separated at the default threshold.** The paired difference is
  +0.06 [+0.00, +0.15] on Hit@10 and +0.01 [-0.08, +0.10] on MRR. Hybrid search mattered when the
  threshold was 0.50 (the first release): the vector arm then returned nothing for 11 of the 34
  queries (Hit@10 0.62) and the full-text arm rescued them. On this corpus hybrid buys
  robustness to the threshold, not a better ranking.
- **The default FlashRank reranker lowers ranking quality here** (MRR -0.20 [-0.33, -0.07] against
  hybrid RRF), and none of the four FlashRank models tried beats hybrid RRF with an interval that
  excludes 0. It is therefore off by default. Nothing was measured on French.
- **The corpus is tiny.** 8 chunks are returned out of 41, so random retrieval already reaches
  Hit@10 0.35, and one query moves Hit@10 by three points.
- **The threshold 0.30 was chosen on these same 34 queries**, with no held-out set. Expect lower
  numbers on new questions.
- **Neither the labels nor the judge is ground truth.** The labels come from a single annotator
  following a written rule; the LLM judge is lenient.

**Answers**, single-shot against the multi-step loop: the agent (`gpt-5.4-mini`) answers each
question, an LLM judge (same model) scores the answer. Three runs per question, mean over questions
with a 95% bootstrap interval:

| Mode | Queries | Faithfulness | Relevance | Completeness | Keyword recall | Searches per answer |
|---|---|---|---|---|---|---|
| single-shot (one search) | all in-scope (34) | 0.93 [0.85, 0.99] | 0.93 [0.85, 1.00] | 0.92 [0.82, 0.99] | 0.86 [0.74, 0.95] | 0.97 |
| multi-step loop (default) | all in-scope (34) | 0.95 [0.92, 0.98] | 0.99 [0.97, 1.00] | 0.95 [0.92, 0.98] | 0.90 [0.80, 0.97] | 1.08 |
| single-shot | multi-hop (12) | 0.92 [0.81, 0.99] | 0.81 [0.60, 0.99] | 0.77 [0.54, 0.96] | 0.74 [0.50, 0.93] | 0.92 |
| multi-step loop | multi-hop (12) | 0.90 [0.82, 0.97] | 0.97 [0.93, 1.00] | 0.88 [0.80, 0.95] | 0.90 [0.77, 1.00] | 1.28 |

How to read these numbers:

- **The loop's gain is not established.** Paired over the 34 questions, loop minus single-shot is
  +0.04 [-0.01, +0.09] on the mean judge score; on the 12 multi-hop questions +0.08 [-0.03, +0.21].
  Every interval contains or touches 0. On single-fact questions the two modes run one search each
  and score the same within noise.
- **Part of the single-shot deficit is an artefact.** With a cap of one search, a model that asks
  for two searches at once has the whole batch refused (16 of 102 single-shot answers hit the cap,
  3 ran no search at all). A fair single-shot would run the first search only; that mode does not
  exist yet.
- **What the loop costs:** 1.08 searches per answer instead of 1 (1.28 on multi-hop), about 5% more
  input tokens, and no measurable latency difference (2.8 s against 2.9 s).
- **Out-of-scope questions (5):** declined 15 times out of 15 in both modes.
- In single-shot mode 8 of 102 in-scope answers declined to answer, against 1 of 102 with the loop.
- The agent and the judge are the same model, and the judge is lenient.

The labelling rule, the stable chunk keys, the threshold sweep, the out-of-scope leakage and the
history of these numbers are in [`data/evaluation/README.md`](data/evaluation/README.md).

### Known limits and next steps

This benchmark is a reproducible demonstration on a toy corpus, not evidence of quality on real
documents. Read the tables with these limits in mind:

- **The answer scores are at the ceiling.** With the loop, 85 of the 102 in-scope answers get the
  maximum on all three judge metrics, so the means rest on about a dozen questions.
- **The LLM judge is unstable.** On one question both modes retrieved the same passages and gave
  the same correct answer; the judge scored faithfulness 1.0 in the three loop runs and 0.0 in the
  three single-shot runs. Elsewhere it is lenient: an answer that missed a fact present in the
  corpus still averaged about 0.9. Completeness is judged against the retrieved passages, not
  against a reference answer; keyword recall is the only answer metric tied to the ground truth.
- **Out-of-scope refusal rests on the LLM, not on retrieval.** Full-text matches are kept whatever
  their cosine similarity, so about 15 chunks reach the model for 3 of the 5 out-of-scope
  questions. Three of those five questions are trivially off-topic, so 15 of 15 declined proves
  little.
- **Scale is untested.** With 41 chunks the vector and full-text indexes are never used, and the
  full-text index only covers the `french` configuration.

Next steps, in order of value: (1) a trustworthy judge (reference answers, a judge from another
model family, its variance measured, a hand-graded sample); (2) a fair single-shot mode that runs
the first search of a parallel batch; (3) held-out questions written after the settings are
frozen, on a larger corpus with distractor documents; (4) a similarity floor for full-text-only
matches, and fusion weights tuned on that held-out set.

### Your own documents

Build a ground truth for your own corpus, then measure:

```bash
# 1. Generate an example dataset from the demo corpus, to see the format
.venv/bin/python -m packages.core.evaluation.evaluator       # writes data/evaluation/sample_ground_truth.json

# 2. Create your own data/evaluation/ground_truth.json (format: data/evaluation/README.md),
#    then link each query to the chunks that should answer it
.venv/bin/python scripts/annotate_ground_truth.py --status
.venv/bin/python scripts/annotate_ground_truth.py            # interactive annotation

# 3. Run the evaluation against the database configured in .env
.venv/bin/python scripts/run_evaluation.py --verbose                         # IR metrics
.venv/bin/python scripts/run_evaluation.py --llm-judge --max-queries 30     # unbiased, LLM-as-judge
.venv/bin/python scripts/run_evaluation.py --eval-responses --max-queries 10 # answer quality (RAGAS-style)
.venv/bin/python scripts/run_evaluation.py --output data/evaluation/eval_$(date +%Y%m%d).json
```

Metrics: Precision@K, Recall@K, MRR, NDCG@K and Hit Rate for retrieval; Faithfulness, Answer
Relevance and Completeness for generation. Annotating expected documents with the system under test
inflates the scores (circular bias), which is why the LLM-as-judge mode exists. See
`packages/core/evaluation/` and `data/evaluation/README.md`.

## Testing and CI

```bash
make test             # backend unit tests (pytest) + frontend tests (Jest)
make test-backend     # pytest tests/unit with coverage
make test-frontend    # Jest
make test-integration # needs live Supabase and OpenAI credentials
make lint             # ruff check --fix + ESLint
make format           # ruff format
```

Unit tests need no credentials: `tests/conftest.py` injects fake ones.

**CI** (`.github/workflows/ci.yml`) runs on pushes and pull requests to `main`, and can be called by
other workflows. Three jobs:
- Backend: `uv sync --python 3.11 --extra dev --locked`, `ruff check`, `ruff format --check`, `pytest tests/unit` with coverage
  (uploaded to Codecov without failing the build).
- Frontend (Node 20): `npm ci`, `npm run lint`, `npx tsc --noEmit`, `npm test`, `npm run build`.
- Security: Trivy filesystem scan (CRITICAL and HIGH, report only) and a Gitleaks secret scan.

**Deploy** (`.github/workflows/deploy.yml`) runs on pushes to `main`, `v*` tags and manual dispatch. It
first calls the CI workflow, then builds the backend and frontend Docker images from `deploy/` and
pushes them to GitHub Container Registry, tagged `latest` (or the git tag) and the commit SHA. It does
not deploy them anywhere. The frontend image gets `NEXT_PUBLIC_API_URL` from the repository variable of
the same name.

## Project structure

```
.
├── .github/workflows/     # ci.yml, deploy.yml
├── assets/                # diagrams/ (mermaid sources + PNG), screenshots/
├── config/                # prompts/ (templates), stopwords.json, agent_overrides.json
├── data/
│   ├── examples/          # Docling tutorial scripts + fictional demo corpus (output/)
│   ├── raw/               # Your documents, notes and scraper config (git-ignored content)
│   ├── processed/         # Scraper output (git-ignored)
│   └── evaluation/        # Ground truth and evaluation results
├── deploy/                # backend.Dockerfile, frontend.Dockerfile
├── packages/              # Shared Python code (pip install -e .)
│   ├── config/            # Settings (frozen dataclasses)
│   ├── core/              # Agents, tools, factory, reranker, query expansion, evaluation/
│   ├── ingestion/         # Readers, chunkers, embedder, persistence
│   ├── scraper/           # Crawl4AI scraper (optional extra)
│   └── utils/             # Supabase client, caches, semantic cache, providers
├── scripts/               # run_evaluation.py, annotate_ground_truth.py, scrape.py, restart-servers.sh, ...
├── services/
│   ├── api/               # FastAPI app (see services/api/README.md)
│   └── web/               # Next.js 15 app (see services/web/README.md)
├── sql/                   # schema.sql, migrations/001-007, removeDocuments.sql
├── supabase/              # Minimal local Supabase config for the demo benchmark
├── tests/                 # unit/, integration/, benchmarks/
├── docker-compose.yml
├── Makefile
└── pyproject.toml
```

## Known limitations

- **The loop is prompt-driven.** The model decides when results are good enough; there is no separate
  grader model. The budget counts every tool call of the turn, and a parallel batch that would exceed
  it is dropped as a whole. A model that writes text in the same message as a tool call ends the turn
  on that text; the prompt forbids it, which reduces the risk without removing it.
- **The default similarity threshold is strict.** On the demo corpus, a third of the in-scope
  benchmark queries retrieve nothing at `SEARCH_SIMILARITY_THRESHOLD=0.50`
  ([Evaluation](#evaluation)). Tune it on your own corpus.
- **Full-text search defaults to French.** `FTS_LANGUAGE` selects the PostgreSQL text-search
  configuration used at query time. The shipped GIN indexes are built for `french`; another language
  works without them on a small corpus (sequential scan), and migration `007` documents the index to
  create for a larger one. Documents and queries must use the same configuration.
- **Keyword heuristics are French-first.** Prompts and the UI are in English and the agent answers in
  the language of the question, but the default stopwords in `config/stopwords.json` (English and Dutch
  lists are also included), the title-boost classifier words are French, and the query-router keywords are French
  with English equivalents.
- The vector column is fixed at 1536 dimensions; a different embedding model needs a schema change and a
  full re-ingestion.
- `sql/schema.sql` is destructive (it drops `documents` and `chunks`): run it once on a new database.
- **The API has no authentication or rate limiting** and must not be exposed publicly as is. Docker
  Compose binds the ports to `127.0.0.1`. Chat sessions are kept in the memory of a single process.
- The `rag` agent only accepts the configured `LLM_MODEL` and `LLM_COMPLEX_MODEL` (`allowed_models` in
  `packages/core/agents/rag_agent.py`), including for model overrides from the UI.
- The `deploy.yml` workflow publishes images only; there is no deployment target in this repository.
- Integration tests and the evaluation scripts need a populated Supabase database and real API keys.

## License

Released under the Apache License 2.0. See [LICENSE](LICENSE).

## References

- LangGraph, [Agentic RAG tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/):
  the grade, rewrite and retry pattern this loop follows.
- G. V. Cormack, C. L. A. Clarke and S. Büttcher, "Reciprocal Rank Fusion outperforms Condorcet and
  individual rank learning methods", SIGIR 2009: the fusion used by `hybrid_search`.
- S. Es, J. James, L. Espinosa-Anke and S. Schockaert, "RAGAS: Automated Evaluation of Retrieval
  Augmented Generation", 2023: the generation metrics (faithfulness, answer relevance).
- Anthropic, [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval), 2024: the
  optional per-chunk context line added at ingestion.
- [PydanticAI](https://ai.pydantic.dev/) (agents, tool loop, usage limits) and
  [Docling](https://github.com/docling-project/docling) (document parsing and chunking).
