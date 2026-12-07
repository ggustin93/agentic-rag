# Web service (Next.js)

Chat UI for Agentic RAG: Next.js 15 (App Router), React, TypeScript, Tailwind CSS and
shadcn/ui components.

## Run

Requires Node 20+ and the API running on port 8000 (see [`../api/README.md`](../api/README.md)).

```bash
cd services/web
npm ci
npm run dev           # http://localhost:3000
```

From the repository root, `make install` installs these dependencies and `make run` starts
both servers.

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000/api/v1` | Base URL of the API. Inlined at build time. |

The default works for local development, so no env file is required. To override it:
`cp .env.example .env.local`.

## Scripts

| Command | Description |
|---------|-------------|
| `npm run dev` | Development server |
| `npm run build` / `npm start` | Production build / server |
| `npm run build:analyze` | Production build with the bundle analyzer (`ANALYZE=true`) |
| `npm run lint` | ESLint |
| `npm test` | Jest + React Testing Library |

CI also runs `npx tsc --noEmit`.

## How streaming works

`src/lib/api-client.ts` calls `POST {NEXT_PUBLIC_API_URL}/chat/stream` with `fetch`, reads the
body through a `ReadableStream` reader and parses the Server-Sent Events frames by hand
(`EventSource` cannot send a POST body). Handled event types: `token`, `sources`, `tool_call`,
`agent_used`, `confidence_warning`, `done`, `error`. `src/hooks/useChat.ts` turns them into chat
state.

## Structure

```
services/web/src/
├── app/                    # App Router: page, layout, /api/health route
├── components/
│   ├── chat/               # Chat container, input, messages, agent selector and settings,
│   │                       # source list, document panel and viewers (PDF pages, chunked, iframe)
│   └── ui/                 # shadcn/ui primitives
├── hooks/                  # useChat, useAgentDefaults, useSystemInfo, useMediaQuery
├── lib/                    # api-client (SSE), highlight-utils (source highlighting), utils
├── types/chat.ts           # Shared types
└── __tests__/              # Jest tests
```
