# Agentic RAG

A chat assistant made of specialised agents, called with an `@mention`. Each agent has its own
prompt, tools and interface component. Two are included: a documentation agent that answers from
your documents with citations, and a weather agent. Others, such as a support or a ticketing
agent, are added through the same registry.

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PydanticAI](https://img.shields.io/badge/PydanticAI-agents-E92063?logo=pydantic&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSE-009688?logo=fastapi&logoColor=white)
![Next.js 15](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)
![PostgreSQL with pgvector](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?logo=postgresql&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-3FCF8E?logo=supabase&logoColor=white)

> **Status: proof of concept.** A personal project that runs end to end, with unit tests and a small
> reproducible benchmark. Not hardened for production: see [8. Limitations](#8-limitations).

![The documentation agent answers a two-part question; the cited PDF is open with the cited passages highlighted](assets/screenshots/viewer-pdf.png)

*Documentation agent: two searches for a two-part question. The cited PDF opens at the cited page,
with the cited passages highlighted.*

- **Agents.** Chosen by `@mention`; each one has its own tools, and a tool result can be rendered
  by its own React component.
- **Documentation agent.** Searches, judges the results and searches again within a per-turn
  budget; hybrid pgvector and full-text search; every cited passage opens in a document viewer.
- **Evaluation.** A reproducible benchmark with bootstrap confidence intervals, including the
  results that do not favour the default design.

[1. Agents and tools](#1-agents-and-tools) · [2. Architecture](#2-architecture) ·
[3. Retrieval loop](#3-retrieval-loop) · [4. Evaluation](#4-evaluation) ·
[5. Quick start](#5-quick-start) · [6. CI/CD](#6-cicd) · [7. Reference](#7-reference) ·
[8. Limitations](#8-limitations)

## 1. Agents and tools

Several specialised agents sit behind one registry. A message goes to the agent named by its
`@mention`, or to the default agent (`rag`). One agent answers each message: there is no planner
and agents do not call each other.

```mermaid
flowchart LR
    U(["User message"]) --> D{{"@mention?"}}
    D -->|"@rag or none"| R["Documentation agent"]
    D -->|"@weather"| W["Weather agent<br/>(example connector)"]
    D -.->|"@ticket, @support, ..."| Y["Your agent"]
    R --> RT["search_knowledge_base<br/>pgvector + full-text"]
    W --> WT["get_weather<br/>public REST API"]
    Y -.-> YT["your tools<br/>company API, ticketing, ..."]
    RT --> RU["Sources + document viewer"]
    WT --> WU["WeatherCard"]
    YT -.-> YU["Your component"]
```

| Agent | Role | Tools | Interface for the tool result |
|---|---|---|---|
| `@rag` (default) | documentation: answers from your documents | `search_knowledge_base` | searches listed, ranked sources, document viewer |
| `@weather` | **example** of a custom API connector | `get_weather` (Open-Meteo, a public API) | `WeatherCard`, with an hourly forecast |
| yours, e.g. `@ticket` | your own systems | async Python functions calling your APIs | your own component, or the generic badge |

The weather agent is only there to show the pattern on a public API. In a real deployment the
same slot takes the organisation's own systems: an internal REST API, a ticketing system, a CRM.

<img src="assets/screenshots/chat-weather.png" alt="Weather agent: the forecast rendered as a card with hourly values" width="560">

*Weather agent: the result of its tool is rendered by a dedicated React component.*

A ticketing agent is not included; adding one takes four steps:

1. **Tool.** `packages/core/tools/ticket_tool.py`: async functions taking `RunContext[RAGContext]`
   and returning a JSON string (as in `weather_tool.py`).
2. **Registration.** One `register_tool(name, function)` per function in
   `packages/core/tools/__init__.py`.
3. **Agent.** `packages/core/agents/ticket_agent.py` (as in `weather_agent.py`): prompt, tool
   names, model and temperature; import it in `_register_builtin_agents()`.
4. **Interface.** The agent's entries in `services/web/src/components/chat/agentConfig.ts`
   (config, list, aliases), and optionally a `TicketCard` in the `toolRenderers` map of
   `ToolCallBadge.tsx`, keyed on the tool's function name.

Not provided: per-user identity, a confirmation step before a write, OAuth. Credentials are read
from the environment. PydanticAI can also attach MCP servers as toolsets
([docs](https://pydantic.dev/docs/ai/mcp/client/)); that is not wired in this repository.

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

Other customisation: prompts (`config/prompts/*.txt.example`, see `config/prompts/README.md`),
per-agent model and temperature overrides (`config/agent_overrides.json`, `/system/agents`
endpoints), and keyword lists for the title boost and highlighting (`config/stopwords.json`).

</details>

## 2. Architecture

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

- **Ingestion (offline).** Docling converts files to Markdown; chunks are embedded and stored in
  Supabase pgvector.
- **Query (runtime).** The API picks the agent, which calls its tools; tokens, tool calls and
  sources are streamed to the browser over Server-Sent Events.

<details>
<summary>What one call to the search tool does</summary>

1. Optional query expansion, then the query is embedded.
2. `hybrid_search` runs in Postgres: vector arm and full-text arm, fused with Reciprocal Rank
   Fusion.
3. The top candidates are rescored by the reranker (if enabled).
4. If the best score is under `OUT_OF_SCOPE_THRESHOLD`, the tool tells the agent to refuse.
5. Title boost is applied and the passages are returned to the agent with their citation numbers.

</details>

## 3. Retrieval loop

How the documentation agent searches. The model drives retrieval through tool calls, within a
per-turn budget:

```mermaid
flowchart LR
    Q(["Question"]) --> S["Search<br/>own query wording"]
    S --> J{{"Results good enough?"}}
    J -->|"no, budget left"| RW["Rewrite or<br/>decompose"]
    RW --> S
    J -->|"yes"| A(["Answer with citations"])
    J -->|"nothing relevant"| X(["Refusal, no sources"])
    J -->|"budget exhausted"| F["Final answer from<br/>passages already found"]
```

1. **Search.** The agent calls `search_knowledge_base` with a query of its own wording.
2. **Judge.** Each result carries a relevance score and a low-confidence marker.
3. **Rewrite or decompose.** Weak results or a multi-part question lead to new queries, up to
   `MAX_TOOL_CALLS_PER_TURN` calls (default 4).
4. **Answer.** The answer cites passages from every search of the turn. A question the corpus
   cannot answer is refused, not answered from memory.

This is the grade, rewrite and retry pattern of the
[LangGraph agentic RAG tutorial](https://langchain-ai.github.io/langgraph/tutorials/rag/langgraph_agentic_rag/),
built on PydanticAI's own tool loop and a usage limit, without a graph framework.

<details>
<summary>Mechanisms, code locations and tests</summary>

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

</details>

## 4. Evaluation

A hand-labelled benchmark on the fictional demo corpus (5 documents, 41 chunks; 34 in-scope and
5 out-of-scope questions), run on a disposable local database for about 0.3 USD of OpenAI calls.

| Retrieval (`hybrid_search`) | Hit@10 | MRR | NDCG@10 |
|---|---|---|---|
| vector-only | 0.94 | 0.77 | 0.71 |
| full-text-only | 1.00 | 0.66 | 0.63 |
| **hybrid RRF (default)** | 1.00 | 0.78 [0.67, 0.88] | 0.74 |
| hybrid + reranker (opt-in) | 1.00 | 0.58 | 0.60 |
| random chunks (chance level) | 0.35 | 0.13 | 0.12 |

| Answers (LLM judge, 3 runs) | Faithfulness | Relevance | Completeness | Searches per answer |
|---|---|---|---|---|
| single search | 0.93 | 0.93 | 0.92 | 0.97 |
| **retrieval loop (default)** | 0.95 | 0.99 | 0.95 | 1.08 |

| Question | Result | Reading |
|---|---|---|
| Does hybrid search beat vector search? | MRR +0.01 [-0.08, +0.10] | not separated at the default threshold |
| Does the loop beat a single search? | judge score +0.04 [-0.01, +0.09] | not established |
| Does the reranker help? | MRR -0.20 [-0.33, -0.07] | no, so it is off by default |
| Are out-of-scope questions declined? | 15 of 15 | yes; three of the five questions are trivially off-topic |

Scope: the retrieval table measures the SQL function `hybrid_search` on 8 returned chunks; the
answer scores cover the documentation agent, judged by the same model that answers. The corpus
is small and that judge is unstable, so these numbers document a method, not production
quality. Full method and history: [`data/evaluation/README.md`](data/evaluation/README.md).

```bash
make demo-db        # local Supabase + schema + migrations + demo corpus
make eval-demo      # IR metrics + LLM judge
make eval-ablation  # retrieval arms compared, bootstrap intervals, no LLM call
make demo-db-stop   # delete the local database
```

<details>
<summary>Settings and full tables with 95% intervals</summary>

Retrieval: 34 in-scope questions, similarity threshold 0.30, 8 results (Hit@10 is computed on
those 8), reranker off, English full-text configuration (`FTS_LANGUAGE=english`; the default is
`french`). The rows measure the SQL function `hybrid_search` called directly; the agent's search
tool adds query expansion and a title boost, which the table does not cover. With an LLM judge in
place of the hand labels, hybrid search scores Hit@10 0.97, MRR 0.77, NDCG@10 0.81 (vector-only:
0.94, 0.73, 0.77).

| Configuration | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only | 0.94 [0.85, 1.00] | 0.77 [0.65, 0.88] | 0.71 [0.60, 0.82] | 0.80 [0.69, 0.90] |
| full-text-only | 1.00 [1.00, 1.00] | 0.66 [0.53, 0.78] | 0.63 [0.53, 0.72] | 0.81 [0.72, 0.89] |
| **hybrid RRF (default)** | 1.00 [1.00, 1.00] | 0.78 [0.67, 0.88] | 0.74 [0.65, 0.83] | 0.86 [0.78, 0.93] |
| hybrid + reranker (opt-in) | 1.00 [1.00, 1.00] | 0.58 [0.47, 0.69] | 0.60 [0.52, 0.68] | 0.86 [0.78, 0.93] |
| random chunks (chance level) | 0.35 | 0.13 | 0.12 | 0.20 |

Answers, end to end: the agent (`gpt-5.4-mini`) answers each question and an LLM judge (same
model) scores the answer, three runs per question.

| Mode | Queries | Faithfulness | Relevance | Completeness | Keyword recall | Searches per answer |
|---|---|---|---|---|---|---|
| single-shot (one search) | all in-scope (34) | 0.93 [0.85, 0.99] | 0.93 [0.85, 1.00] | 0.92 [0.82, 0.99] | 0.86 [0.74, 0.95] | 0.97 |
| multi-step loop (default) | all in-scope (34) | 0.95 [0.92, 0.98] | 0.99 [0.97, 1.00] | 0.95 [0.92, 0.98] | 0.90 [0.80, 0.97] | 1.08 |
| single-shot | multi-hop (12) | 0.92 [0.81, 0.99] | 0.81 [0.60, 0.99] | 0.77 [0.54, 0.96] | 0.74 [0.50, 0.93] | 0.92 |
| multi-step loop | multi-hop (12) | 0.90 [0.82, 0.97] | 0.97 [0.93, 1.00] | 0.88 [0.80, 0.95] | 0.90 [0.77, 1.00] | 1.28 |

</details>

<details>
<summary>How to read the results</summary>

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

</details>

<details>
<summary>Limits and next steps</summary>

- The corpus is tiny: 8 chunks are returned out of 41, so random retrieval already reaches Hit@10
  0.35, and one question moves Hit@10 by three points. Scale is untested.
- The answer scores are at the ceiling: 85 of the 102 in-scope answers get the maximum on all
  three metrics, so the means rest on about a dozen questions.
- The LLM judge is unstable. On one question both modes gave the same correct answer from the same
  passages; the judge scored faithfulness 1.0 in three runs and 0.0 in three others. Completeness
  is judged against the retrieved passages, not a reference answer.
- The threshold 0.30 was chosen on the same 34 questions, and the labels come from one annotator.

Next steps, in order of value:

1. A trustworthy judge: reference answers, another model family, its variance measured.
2. A fair single-search mode.
3. Held-out questions on a larger corpus with distractor documents.
4. A benchmark that follows the search tool's full path.
5. A similarity floor for full-text-only matches.

</details>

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

## 5. Quick start

Prerequisites:

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you), Node.js 20+ with npm, `make`
- `psql` (PostgreSQL client)
- A [Supabase](https://supabase.com) project (pgvector is available on Supabase), or Docker and the
  Supabase CLI for a local one (`make demo-db`, see [Evaluation](#4-evaluation))
- An OpenAI API key

```bash
# 1. Clone and configure
git clone https://github.com/ggustin93/agentic-rag.git
cd agentic-rag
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

## 6. CI/CD

| Stage | Trigger | What runs |
|---|---|---|
| Pre-commit | every commit | Ruff, ESLint, `tsc`, secret detection |
| [CI](.github/workflows/ci.yml) | push and pull request to `main` | backend: Ruff, pytest with coverage; frontend: ESLint, `tsc`, Jest, build; security: Trivy, Gitleaks |
| [Deploy](.github/workflows/deploy.yml) | `v*` tags, or a manual run | CI, then two Docker images pushed to GitHub Container Registry |

The Deploy workflow publishes images only; there is no deployment target in this repository.

<details>
<summary>Test commands</summary>

```bash
make test             # backend unit tests (pytest) + frontend tests (Jest)
make test-backend     # pytest tests/unit with coverage
make test-frontend    # Jest
make test-integration # needs live Supabase and OpenAI credentials
make lint             # ruff check --fix + ESLint
make format           # ruff format
```

Unit tests need no credentials: `tests/conftest.py` injects fake ones.

</details>

## 7. Reference

<details>
<summary>Features</summary>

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

</details>

<details>
<summary>Design decisions</summary>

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

</details>

<details>
<summary>Configuration</summary>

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

## 8. Limitations

- **The loop is prompt-driven.** The model decides when results are good enough; there is no separate
  grader model. The budget counts every tool call of the turn, and a parallel batch that would exceed
  it is dropped as a whole. A model that writes text in the same message as a tool call ends the turn
  on that text; the prompt forbids it, which reduces the risk without removing it.
- **Conversation memory is minimal.** The agent receives a one-line summary of the previous
  question, not the full history, so follow-up questions that depend on earlier answers are weak.
- **Thresholds are corpus-dependent.** The defaults (0.30) were tuned on the demo benchmark
  ([Evaluation](#4-evaluation)). Tune them on your own corpus.
- **Keyword heuristics are French-first.** Prompts and the UI are in English and the agent answers in
  the language of the question, but the title-boost classifier words are French, and the default
  stopwords and query-router keywords are French with English equivalents.
- **The API has no authentication or rate limiting** and must not be exposed publicly as is. Docker
  Compose binds the ports to `127.0.0.1`. Chat sessions are kept in the memory of a single process.

<details>
<summary>Further limitations</summary>

- **Full-text search defaults to French.** `FTS_LANGUAGE` selects the PostgreSQL text-search
  configuration used at query time. The shipped GIN indexes are built for `french`; another language
  works without them on a small corpus (sequential scan), and migration `007` documents the index to
  create for a larger one. Documents and queries must use the same configuration.
- **PDF highlighting is approximate.** A line of the PDF is highlighted when its text appears in a
  cited chunk; very short lines (table cells, page numbers) fall back to search-term matching.
- The vector column is fixed at 1536 dimensions; a different embedding model needs a schema change and a
  full re-ingestion.
- `sql/schema.sql` is destructive (it drops `documents` and `chunks`): run it once on a new database.
- The `rag` agent only accepts the configured `LLM_MODEL` and `LLM_COMPLEX_MODEL` (`allowed_models` in
  `packages/core/agents/rag_agent.py`), including for model overrides from the UI.
- The `deploy.yml` workflow publishes images only; there is no deployment target in this repository.
- Integration tests and the evaluation scripts need a populated Supabase database and real API keys.

</details>

## 9. References and license

Started from Cole Medin's [docling-rag-agent](https://github.com/coleam00/ottomator-agents/tree/main/docling-rag-agent)
(MIT): the Docling tutorial scripts and the demo corpus in `data/examples/` come from it, as do the first
versions of the ingestion code. See [NOTICE](NOTICE).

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

Released under the Apache License 2.0. See [LICENSE](LICENSE).
