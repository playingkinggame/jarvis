# Architecture

GitPilot AI is one FastAPI process with a SQLite database, an async GitHub
client, a bounded LLM agent and a static frontend. No worker process, no
message broker and no external service is required.

## Layers

```
static/                 HTML + CSS + ES modules (no build, no framework)
backend/main.py         app factory, middleware, lifespan, router mounting
backend/routes/         HTTP surface, one module per area
backend/schemas.py      Pydantic v2 request/response contracts
backend/agent/          bounded tool loop, registry, confirmations, intent
backend/llm/            router (Groq -> Gemini), provider clients, prompts
backend/github_api/     shared async REST client and endpoint modules
backend/pipeline/       ingest, scan, sensitive, metadata, README, git, publish
backend/memory/         action log, key/value memory, recall, index, summaries
backend/jobs/           managed asyncio task runner and scheduler
backend/events.py       in-process pub/sub and SSE framing
backend/models.py       SQLAlchemy models
backend/db.py           engine (WAL), sessions, schema bootstrap
```

Dependencies point downward: routes → services → clients/models. The frontend
talks only to the HTTP API.

## Request flow: chat

1. `POST /api/chat` validates the message list; only `user`/`assistant` text is
   accepted from the client.
2. `run_agent` builds a system prompt from stored memory and intent hints, then
   opens a session in the in-process session map (2-hour TTL).
3. `llm.router.complete` tries Groq, falls back to Gemini on rate limits,
   timeouts, 5xx, empty completions or unusable tool calls.
4. Tool calls are executed in order. `read` tools run immediately, `write`
   tools are simulated under `DRY_RUN`, and `destructive` tools pause with a
   confirmation token stored server-side.
5. Every outcome is appended as a `tool` message, logged to `action_logs`
   (redacted) and published as an SSE event.
6. The loop is bounded by `MAX_AGENT_TOOL_CALLS`; when the budget is exhausted
   the assistant explains and stops.

## Request flow: publishing

1. Source resolution: a local folder or an extracted upload under `workspace/`.
2. `scan_project` builds a structural summary (languages, manifests,
   frameworks, tests) without sending contents anywhere.
3. `scan_sensitive` blocks environment files, keys, credential JSON, databases
   and secret-shaped content; blocked paths never reach a prompt or a commit.
4. Metadata and README are generated (LLM with deterministic fallback), a
   commit plan is built, and duplicates are checked against local index +
   GitHub.
5. The preview is persisted as a `Job` and returned. Nothing is pushed.
6. `POST /api/publish/approve` re-reads the job, copies the allowed files to a
   temp git repository, commits with fixed argument lists, and pushes with the
   token passed per command. Never force-pushes; the token is never in a remote
   URL.

## Data model

| Table | Purpose |
| --- | --- |
| `action_logs` | Durable tool history with redacted inputs and summaries |
| `jobs` | Publishing jobs and their preview payload |
| `user_memory` | Owner preferences and assistant memory |
| `daily_summaries` | Generated daily/weekly summaries |
| `repo_index` | Local mirror of repositories for search and duplicates |
| `profile_snapshots` | Cached GitHub profile (single row) |
| `chat_turns` | Persisted conversation turns per session |

SQLite runs in WAL mode with a busy timeout so the web process, the SSE stream
and the scheduler can share the file.

## Background work

`jobs/scheduler.py` owns a single managed task. It refreshes the repository
index every six hours after a short startup delay when `BACKGROUND_JOBS=true`
and a token exists. Summaries and profile refreshes stay on demand so
background work never spends LLM credits unasked.

## Events

`events.py` keeps a bounded recent buffer and one queue per SSE subscriber.
Publishing is safe from sync or async code on the loop; a slow client drops the
oldest queued event instead of blocking. Events are ephemeral — the action log
is the durable record.

## Frontend

`static/index.html` is a shell with seven views. Each `static/js/*.js` module
owns one view and imports the shared `api.js` helpers. Views load data when
opened, so a cold page makes no GitHub calls beyond the status poll. Theme
choice persists in `localStorage`; chat history persists server-side and the
client keeps the last 40 messages for the next turn.
