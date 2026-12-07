# Agentic RAG

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg)
![Next.js 15](https://img.shields.io/badge/Next.js-15-black.svg)
![PydanticAI](https://img.shields.io/badge/agents-PydanticAI-E92063.svg)
![pgvector](https://img.shields.io/badge/search-pgvector%20%2B%20full--text-336791.svg)

Question answering with citations over your own documents, in which the language model drives
retrieval: it searches, judges the results, and reformulates or decomposes the question before it
answers. Retrieval is one tool among others: any connector can be added the same way, for example
a ticketing system ([Connectors](#connectors)).

**What this repository demonstrates**

- A multi-step retrieval loop built on PydanticAI's native tool calls, bounded by a per-turn
  budget, without a graph framework.
- Hybrid retrieval in a single SQL function: pgvector and PostgreSQL full-text search, fused by
  Reciprocal Rank Fusion.
- Traceable answers: every search the agent ran is shown, and every cited source opens in an
  integrated document viewer with the cited passages highlighted.
- A tool registry through which further connectors are added, and an interface per agent: a tool
  result can be rendered by its own React component instead of plain text.
- A reproducible benchmark with bootstrap confidence intervals, reported with its limits,
  including the results that do not favour the default design.

![A question answered from a PDF; the cited source is open in the integrated viewer](assets/screenshots/viewer-pdf.png)

*A cited source opened in the integrated viewer: the PDF opens at the cited page, with the cited
passages highlighted. Text sources get the same treatment.*

| One answer built from two searches | An agent with its own interface component |
|---|---|
| ![An answer built from two searches, with both queries and the cited sources shown](assets/screenshots/chat-multi-search.png) | ![Weather agent answer rendered as a WeatherCard](assets/screenshots/chat-weather.png) |

**Findings in brief** (fictional demo corpus, 34 in-scope questions, 95% bootstrap intervals;
details and limits in [Evaluation](#evaluation))

- Retrieval: Hit@10 1.00 and MRR 0.78 [0.67, 0.88] for hybrid search, against 0.94 and 0.77 for
  vector search alone. The two are not separated at the default threshold.
- Answers: faithfulness 0.95, relevance 0.99, completeness 0.95 with the loop; out-of-scope
  questions declined 15 times out of 15. The loop's gain over a single search is not established
  (+0.04 [-0.01, +0.09]).
- The cross-encoder reranker lowered ranking quality on this benchmark, so it is off by default.
- The corpus is small (41 chunks) and the LLM judge is imperfect: these numbers show a method,
  not production quality.

## Architecture

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial", "fontSize": "14px", "lineColor": "#8a94a3", "edgeLabelBackground": "#ffffff", "clusterBkg": "#ffffff", "clusterBorder": "#d5dae1"}, "flowchart": {"curve": "monotoneX", "nodeSpacing": 24, "rankSpacing": 56, "padding": 14, "subGraphTitleMargin": {"top": 8, "bottom": 8}, "htmlLabels": true}}}%%
flowchart LR

    USER(["<b>User</b>"]):::actor

    subgraph APP["APPLICATION"]
        WEB["<b>Web / Chat UI</b><br/><code>Next.js 15</code>"]:::compute
        API["<b>API</b><br/><code>FastAPI</code> · REST + SSE"]:::compute
    end

    subgraph ORCH["ORCHESTRATION"]
        REGISTRY["<b>Agent Registry</b><br/>prompts · tool scopes · model"]:::config
        ROUTER{{"<b>Agent Dispatch</b><br/>@mention or default"}}:::decision
    end

    subgraph AGENTS["AGENTS · PydanticAI"]
        KNOW["<b>RAG Agent</b><br/>answers with citations"]:::agent
        WEATHER["<b>Weather Agent</b><br/>external API example"]:::agent
    end

    subgraph TOOLS["SCOPED TOOLS"]
        SEARCH["<b>Knowledge Search</b><br/>hybrid · RRF · title boost"]:::tool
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

**Ingestion (offline).** Files are converted to Markdown by Docling, split into chunks, optionally
enriched with LLM context, embedded and stored in `documents` and `chunks` tables.

**Query (runtime).** The API picks an agent from an optional `@mention`. The `rag` agent runs the
retrieval loop below. Each call to `search_knowledge_base` does the following:

1. Optional query expansion, then the query is embedded.
2. `hybrid_search` runs in Postgres: vector arm and full-text arm, fused with RRF.
3. The top candidates are rescored by the reranker (if enabled).
4. If the best score is under `OUT_OF_SCOPE_THRESHOLD`, the tool tells the agent to refuse.
5. Title boost is applied and the passages are returned to the agent with their citation numbers.

The backend streams tokens, tool calls and sources over Server-Sent Events; the Next.js client
reads the stream with `fetch` and a `ReadableStream` reader.

## The retrieval loop

"Agentic" has a narrow meaning here. Retrieval is not a fixed step that runs once before
generation: the model drives it through tool calls, within a per-turn budget.

1. **Search.** The agent calls `search_knowledge_base` with a query of its own wording. It may skip
   the search when the message needs no documents (a greeting, a question about its capabilities).
2. **Judge.** Each result carries a relevance score and a low-confidence marker. The agent decides
   whether the retrieved passages answer the question.
3. **Rewrite and retry.** When results are weak, or the question has several parts, the agent
   reformulates the query or issues one query per part, up to `MAX_TOOL_CALLS_PER_TURN` calls.
4. **Answer.** The answer cites passages from every search of the turn. Citation numbers are stable
   across searches, and a question the corpus cannot answer is refused, not answered from memory.

This is the grade, rewrite and retry pattern of the
[LangGraph agentic RAG tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/),
implemented with the model's own tool-calling loop, constrained by the prompt, the tool output and
a usage limit. The loop governs retrieval only: which agent answers is chosen by an explicit
`@mention`, not by a planner.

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

## Connectors

A tool is an async Python function registered by name. An agent lists the tools it may call, and a
tool that returns JSON can be rendered in the chat by a React component keyed on the function
name. Any service reachable from such a function can therefore be connected: a ticketing system, a
CRM, a calendar, an internal REST API.

The repository ships one worked example, a weather agent that calls the Open-Meteo API and renders
its result as a card (second screenshot above). A ticketing connector is not included; it would
follow the same four steps, ending with its own card for a ticket:

1. **Tool.** `packages/core/tools/ticket_tool.py`: an async function taking
   `RunContext[RAGContext]` (as in `weather_tool.py`) and returning a JSON string, for example
   `create_ticket`, `get_ticket`, `update_ticket`.
2. **Registration.** `register_tool("ticket", ...)` in `packages/core/tools/__init__.py`.
3. **Agent.** `packages/core/agents/ticket_agent.py`, modelled on `weather_agent.py`, with its
   prompt and `enabled_tools`; import it in `_register_builtin_agents()`.
4. **Interface.** An entry in `services/web/src/components/chat/agentConfig.ts`, and optionally a
   `TicketCard` in the `toolRenderers` map of `ToolCallBadge.tsx`. Tools without a renderer get a
   generic badge.

<details>
<summary>Agent registration and the tool-to-interface contract</summary>

```python
from packages.core.agents import AgentConfig, register_agent

register_agent(
    AgentConfig(
        id="ticket",
        name="Ticketing",
        icon="T",
        system_prompt="You are ...",
        enabled_tools=["ticket"],
        aliases=["tickets"],
    )
)
```

Every `tool_call` SSE event carries `tool_name`, `tool_args` and `tool_result`
(`services/api/app/api/chat.py`), and `agent_used` says which agent answered. The frontend stores
them on the assistant message (`services/web/src/hooks/useChat.ts`). `tool_result` reaches the
frontend as a string, so a tool that drives a component must return JSON; a renderer that returns
`null` falls back to the generic badge. Without the interface step the backend still serves the
agent (`@ticket ...` works through the API), but the chat box does not recognise the mention.

</details>

What the extension point does not provide: credentials are read from the environment (the
dependency object `RAGContext` is fixed), and there is no per-user identity, no confirmation step
before a write, and no MCP or OAuth integration.

Other customisation: prompts (`config/prompts/*.txt.example`, see `config/prompts/README.md`),
per-agent model and temperature overrides (`config/agent_overrides.json`, `/system/agents`
endpoints), and keyword lists for the title boost and highlighting (`config/stopwords.json`).

## Evaluation

The repository ships a hand-labelled ground truth for the fictional demo corpus (5 documents, 41
chunks): 39 questions, of which 22 single-fact, 12 multi-hop and 5 out-of-scope. With Docker, the
Supabase CLI and `psql` installed, the benchmark runs on a disposable local database for about
0.3 USD of OpenAI calls:

```bash
make demo-db        # local Supabase + schema + migrations + ingest data/examples/output/
make eval-demo      # IR metrics + LLM-as-judge -> data/evaluation/eval_demo*.json
make eval-ablation  # retrieval arms compared, bootstrap intervals, no LLM call
make demo-db-stop   # delete the local database
```

**Retrieval.** 34 in-scope questions, similarity threshold 0.30, 8 results, reranker off, English
full-text configuration (`FTS_LANGUAGE=english`; the default is `french`). Mean with a 95%
bootstrap interval over questions. These rows measure the SQL function `hybrid_search` called
directly; the agent's search tool adds query expansion and a title boost on top, which this table
does not cover.

| Configuration | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only | 0.94 [0.85, 1.00] | 0.77 [0.65, 0.88] | 0.71 [0.60, 0.82] | 0.80 [0.69, 0.90] |
| full-text-only | 1.00 [1.00, 1.00] | 0.66 [0.53, 0.78] | 0.63 [0.53, 0.72] | 0.81 [0.72, 0.89] |
| **hybrid RRF (default)** | 1.00 [1.00, 1.00] | 0.78 [0.67, 0.88] | 0.74 [0.65, 0.83] | 0.86 [0.78, 0.93] |
| hybrid + reranker (opt-in) | 1.00 [1.00, 1.00] | 0.58 [0.47, 0.69] | 0.60 [0.52, 0.68] | 0.86 [0.78, 0.93] |
| random chunks (chance level) | 0.35 | 0.13 | 0.12 | 0.20 |

Hit@10 is computed on the 8 results returned. With an LLM judge in place of the hand labels,
hybrid search scores Hit@10 0.97, MRR 0.77, NDCG@10 0.81 (vector-only: 0.94, 0.73, 0.77).

**Answers**, end to end: the agent (`gpt-5.4-mini`) answers each question and an LLM judge (same
model) scores the answer. Three runs per question.

| Mode | Queries | Faithfulness | Relevance | Completeness | Keyword recall | Searches per answer |
|---|---|---|---|---|---|---|
| single-shot (one search) | all in-scope (34) | 0.93 [0.85, 0.99] | 0.93 [0.85, 1.00] | 0.92 [0.82, 0.99] | 0.86 [0.74, 0.95] | 0.97 |
| multi-step loop (default) | all in-scope (34) | 0.95 [0.92, 0.98] | 0.99 [0.97, 1.00] | 0.95 [0.92, 0.98] | 0.90 [0.80, 0.97] | 1.08 |
| single-shot | multi-hop (12) | 0.92 [0.81, 0.99] | 0.81 [0.60, 0.99] | 0.77 [0.54, 0.96] | 0.74 [0.50, 0.93] | 0.92 |
| multi-step loop | multi-hop (12) | 0.90 [0.82, 0.97] | 0.97 [0.93, 1.00] | 0.88 [0.80, 0.95] | 0.90 [0.77, 1.00] | 1.28 |

**What is and is not shown**

- **Hybrid and vector-only are not separated at the default threshold** (paired difference +0.06
  [+0.00, +0.15] on Hit@10, +0.01 [-0.08, +0.10] on MRR). Hybrid search mattered at the earlier
  threshold of 0.50, where the vector arm returned nothing for 11 of the 34 questions. On this
  corpus it buys robustness to the threshold, not a better ranking.
- **The loop's gain is not established.** Loop minus single-shot is +0.04 [-0.01, +0.09] on the
  mean judge score, and +0.08 [-0.03, +0.21] on the multi-hop questions. Part of the single-shot
  deficit is an artefact: with a budget of one search, a parallel batch of two is refused whole.
  The loop costs 1.08 searches per answer and about 5% more input tokens, with no measurable
  latency difference (2.8 s).
- **The reranker lowers ranking quality here** (MRR -0.20 [-0.33, -0.07] against hybrid search),
  and none of the four FlashRank models tried beats hybrid search. Nothing was measured on French.
- **Out-of-scope questions** were declined 15 times out of 15, but three of the five are trivially
  off-topic, and refusal rests on the model: full-text matches reach it whatever their similarity.

**Limits**

- The corpus is tiny: 8 chunks are returned out of 41, so random retrieval already reaches Hit@10
  0.35, and one question moves Hit@10 by three points. Scale is untested.
- The answer scores are at the ceiling: 85 of the 102 in-scope answers get the maximum on all
  three metrics, so the means rest on about a dozen questions.
- The LLM judge is unstable. On one question both modes gave the same correct answer from the same
  passages; the judge scored faithfulness 1.0 in three runs and 0.0 in three others. Completeness
  is judged against the retrieved passages, not a reference answer.
- The threshold 0.30 was chosen on the same 34 questions, and the labels come from one annotator.

Next steps, in order of value: a trustworthy judge (reference answers, another model family, its
variance measured); a fair single-shot mode; held-out questions on a larger corpus with distractor
documents; a benchmark that follows the tool's full path; a similarity floor for full-text-only
matches. The method, the threshold sweep, the out-of-scope leakage and the history of these
numbers are in [`data/evaluation/README.md`](data/evaluation/README.md); the result files are
committed next to it.

<details>
<summary>Evaluating your own documents</summary>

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

</details>

## Design decisions

- **The model's own tool loop, not a graph framework.** The loop has one tool and one stopping
  rule; a usage limit and a forced final answer cover it in one short module
  (`packages/core/agent_loop.py`), and it is tested with a scripted model.
- **Fusion in SQL.** One function with switchable arms (`hybrid`, `vector`, `fts`) keeps retrieval
  in a single round trip and lets the ablation run on the query the application ships.
- **Reranker off by default.** It was measured and it hurt; it stays available as an option.
- **Thresholds at 0.30.** At 0.50 a third of the benchmark questions retrieved nothing from the
  vector arm. The value is tuned on the benchmark itself and should be re-tuned per corpus.
- **Refusal by citation.** An answer that cites no passage shows no sources and is not cached,
  which replaced a list of refusal phrases.

## Quick start

Follow these steps in order. Prerequisites:

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you), Node.js 20+ with npm, `make`
- `psql` (PostgreSQL client)
- A [Supabase](https://supabase.com) project (pgvector is available on Supabase), or Docker and the
  Supabase CLI for a local one (`make demo-db`, see [Evaluation](#evaluation))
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

<details>
<summary>Notes: migrations, your own files, Docker</summary>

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
- For an English corpus set `FTS_LANGUAGE=english` in `.env` (the default is `french`).
- A PDF example outside the benchmark corpus is in `data/examples/pdf/`; append it with
  `.venv/bin/python -m packages.ingestion.ingest --documents data/examples/pdf/ --no-clean` to try
  the PDF viewer.

</details>

## Features

- **Ingestion** (`packages/ingestion`): Docling reader for PDF, Word, PowerPoint, Excel, HTML,
  Markdown, text and audio; token-aware chunking that keeps headings and tables together;
  embeddings in Supabase pgvector with an HNSW index. Optional: an LLM context line per chunk,
  image descriptions, a Crawl4AI web scraper.
- **Retrieval** (`packages/core`): hybrid search in SQL with RRF, title boost, LLM query expansion,
  out-of-scope detection. Optional: cross-encoder reranker (FlashRank, BGE or Jina), semantic
  cache in pgvector.
- **Agents and API** (`packages/core`, `services/api`): PydanticAI agents chosen by `@mention`
  (`rag`, `weather`), a tool registry and an agent factory, a default and a "complex" model
  selected by a keyword heuristic, OpenAI-compatible providers, and an SSE stream with events
  `token`, `sources`, `tool_call`, `agent_used`, `confidence_warning`, `done` and `error`.
- **Web UI** (`services/web`): streaming chat, each search of a turn listed with its query, ranked
  sources, a document viewer (PDF pages or text, cited passages and search terms highlighted), agent
  selector and per-agent settings.

<details>
<summary>Configuration reference</summary>

Settings are read from environment variables (`.env` at the repository root) into frozen dataclasses in
`packages/config/__init__.py`. Required variables: `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`,
`OPENAI_API_KEY`. [`.env.example`](.env.example) lists every variable the code reads.
Defaults when a variable is unset:

| Variable | Default | Meaning |
|----------|---------|---------|
| `LLM_MODEL` | `gpt-5.4-mini` | Chat model. The `rag` agent allows exactly `LLM_MODEL` and `LLM_COMPLEX_MODEL` |
| `LLM_COMPLEX_MODEL` | `gpt-5.4` | Model for queries a keyword heuristic marks as complex |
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

</details>

<details>
<summary>API endpoints</summary>

All routes are under `/api/v1` except `GET /health`. Interactive docs are at `/docs`.

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/chat/stream` | Chat, streamed as Server-Sent Events |
| DELETE | `/api/v1/chat/sessions/{session_id}` | Clear server-side session state |
| GET | `/api/v1/chat/health` | Chat router health |
| GET | `/api/v1/agents` | List agents |
| GET | `/api/v1/agents/current` | Current agent |
| POST | `/api/v1/agents/switch/{agent_id}` | Switch agent |
| GET | `/api/v1/documents/{file_path}` | Serve a document found under `data/raw/`, `data/processed/` or `data/examples/` |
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

</details>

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

<details>
<summary>Project structure</summary>

```
.
├── .github/workflows/     # ci.yml, deploy.yml
├── assets/                # diagrams/ (mermaid sources + PNG), screenshots/
├── config/                # prompts/ (templates), stopwords.json, agent_overrides.json
├── data/
│   ├── examples/          # Docling tutorial scripts + fictional demo corpus (output/), PDF example (pdf/)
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

</details>

## Known limitations

- **The loop is prompt-driven.** The model decides when results are good enough; there is no separate
  grader model. The budget counts every tool call of the turn, and a parallel batch that would exceed
  it is dropped as a whole. A model that writes text in the same message as a tool call ends the turn
  on that text; the prompt forbids it, which reduces the risk without removing it.
- **Conversation memory is minimal.** The agent receives a one-line summary of the previous
  question, not the full history, so follow-up questions that depend on earlier answers are weak.
- **Thresholds are corpus-dependent.** The defaults (0.30) were tuned on the demo benchmark
  ([Evaluation](#evaluation)). Tune them on your own corpus.
- **Full-text search defaults to French.** `FTS_LANGUAGE` selects the PostgreSQL text-search
  configuration used at query time. The shipped GIN indexes are built for `french`; another language
  works without them on a small corpus (sequential scan), and migration `007` documents the index to
  create for a larger one. Documents and queries must use the same configuration.
- **Keyword heuristics are French-first.** Prompts and the UI are in English and the agent answers in
  the language of the question, but the title-boost classifier words are French, and the default
  stopwords and query-router keywords are French with English equivalents.
- **PDF highlighting is approximate.** A line of the PDF is highlighted when its text appears in a
  cited chunk; very short lines (table cells, page numbers) fall back to search-term matching.
- The vector column is fixed at 1536 dimensions; a different embedding model needs a schema change and a
  full re-ingestion.
- `sql/schema.sql` is destructive (it drops `documents` and `chunks`): run it once on a new database.
- **The API has no authentication or rate limiting** and must not be exposed publicly as is. Docker
  Compose binds the ports to `127.0.0.1`. Chat sessions are kept in the memory of a single process.
- The `rag` agent only accepts the configured `LLM_MODEL` and `LLM_COMPLEX_MODEL` (`allowed_models` in
  `packages/core/agents/rag_agent.py`), including for model overrides from the UI.
- The `deploy.yml` workflow publishes images only; there is no deployment target in this repository.
- Integration tests and the evaluation scripts need a populated Supabase database and real API keys.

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

## License

Released under the Apache License 2.0. See [LICENSE](LICENSE).
