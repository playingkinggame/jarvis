# Setup

GitPilot AI is a local-first FastAPI app with a no-build frontend. It binds to
`127.0.0.1:8000`, stores data in SQLite, and never sends secrets to a model.

## Requirements

- Python 3.11+ (tested on 3.12, Windows 11)
- Git 2.30+ on `PATH` (used by the publisher)
- A GitHub token: `repo` (or fine-grained Contents + Pull requests + Issues +
  Actions + Metadata), plus `workflow` for Actions, `read:org`, `read:user`,
  `read:packages` and `security_events` if you want those panels populated
- A Groq key and/or a Gemini key for chat and generated README/metadata

## Windows quick start

```bat
run.bat
```

The script creates `.venv`, installs `requirements.txt`, copies `.env.example`
to `.env` when missing, and starts the server at <http://127.0.0.1:8000>.

Manual equivalent:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
notepad .env
python main.py
```

## macOS / Linux quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
$EDITOR .env
python main.py
```

## Configure `.env`

`.env` is git-ignored and must never be committed. Every variable is listed in
`.env.example`; credentials are placeholders and the two model names are the
real defaults. Placeholder values (`..._here`, `generate_a_long_random_string`)
are treated as unset, so copying the example file is safe.

| Variable | Purpose | Default |
| --- | --- | --- |
| `GROQ_API_KEY` | Primary LLM key | empty |
| `NVIDIA_API_KEY` | Third provider, free NVIDIA NIM key (https://build.nvidia.com) | empty (skipped) |
| `NVIDIA_MODEL` | NVIDIA model id | `openai/gpt-oss-20b` |
| `OLLAMA_MODEL` | Local last-resort model, e.g. `qwen3:4b` (text only) | empty (skipped) |
| `OLLAMA_HOST` / `OLLAMA_NUM_CTX` / `OLLAMA_TIMEOUT_SECONDS` | Ollama address, context window, wait time | `http://127.0.0.1:11434` / `8192` / `90` |
| `GROQ_MODEL` | Groq model | `openai/gpt-oss-120b` |
| `GEMINI_API_KEY` | Fallback LLM key | empty |
| `GEMINI_MODEL` | Gemini model | `gemini-3.8-flash` |
| `GITHUB_TOKEN` | GitHub API token | empty |
| `GITHUB_USERNAME` | Account handle | empty |
| `OWNER_NAME`, `OWNER_BIO` | Assistant persona | empty |
| `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL` | Commit identity | GitHub profile |
| `DRY_RUN` | Simulate every write | `true` |
| `AUTO_APPROVE` | Skip the publish approval card | `false` |
| `MAX_AGENT_TOOL_CALLS` | Tool budget per turn | `12` |
| `MAX_UPLOAD_MB` | Zip upload limit | `100` |
| `BACKGROUND_JOBS` | Periodic repo-index refresh | `true` |
| `WEBHOOK_SECRET` | HMAC secret for inbound webhooks | empty |
| `PUBLIC_BASE_URL` | Callback base URL | `http://127.0.0.1:8000` |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Poster art via Workers AI (optional) | empty |
| `POLLINATIONS_TOKEN` | Optional Pollinations tier | empty |
| `TAVILY_API_KEY`, `SERPAPI_API_KEY` | Web search + news (one is enough) | empty |
| `FINNHUB_API_KEY`, `ALPHAVANTAGE_API_KEY` | Stock quote providers (Yahoo is keyless) | empty |
| `DEFAULT_LOCATION` | Default city for weather | empty |
| `TIMEZONE` | Local time for chat and data | `Asia/Kolkata` |
| `AI_LABEL_DEFAULT` | Add an AI-generated note to poster captions | `false` |

## Posters and live answers

Both features are optional and degrade one provider at a time; startup never
fails because a key is missing.

1. **Poster art** — create a Cloudflare API token with *Workers AI: Read* and
   copy the account id from **Workers & Pages → Account details** into
   `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN`. Without them the studio
   uses Pollinations; set `POLLINATIONS_TOKEN` for the keyed endpoint.
2. **Web search** — create a Tavily key at <https://app.tavily.com/home>. Add
   `SERPAPI_API_KEY` (from <https://serpapi.com/manage-api-key>) as the
   automatic fallback when Tavily is missing or out of quota.
3. **Stocks** — `FINNHUB_API_KEY` (<https://finnhub.io/register>) and/or
   `ALPHAVANTAGE_API_KEY` are tried before keyless Yahoo Finance.
4. **Weather / crypto / FX** — no keys: Open-Meteo, CoinGecko and
   open.er-api.com. Set `DEFAULT_LOCATION` and `TIMEZONE` for defaults.
5. Set `DRY_RUN=true` while trying posters, then `false` to publish for real
   (Instagram still needs a reachable `PUBLIC_BASE_URL`).

Verify readiness in `GET /api/hub/status` under `integrations.images`,
`integrations.search` and `integrations.stocks`.

Example prompts:

- "Make a poster about World Soil Day and show it to me"
- "Post it" → Approve card → published (or simulated under `DRY_RUN`)
- "Change the headline to Grow something today" / "make it darker" / "regenerate"
- "Weather in Ambattur tomorrow?"
- "TCS share price?"
- "Latest news on ISRO"
- "Convert 250 USD to INR"

## Run

```bash
python main.py
```

Docs: <http://127.0.0.1:8000/api/docs>. UI: <http://127.0.0.1:8000/>.

## Verify the install

1. `GET /api/health` returns `{"status": "ok"}`.
2. `GET /api/status` shows the version, `dry_run`, both providers with model
   names, `db_ok: true` and `action_count`.
3. The UI loads at `/`. The sidebar shows provider and dry-run badges.
4. Settings → *Check GitHub token* reports scopes and the rate limit.
5. Repositories → *Refresh index* populates the local index (needs a token).
6. Chat answers a simple question; without an LLM key it returns a clear 503.

## Tests

```bash
python -m pytest -q
```

The suite uses a fake HTTP transport and fake LLM providers; it needs no
credentials and never calls GitHub. It does write small rows to the local
SQLite file (memories, actions, index entries, preview jobs).

## Troubleshooting

- **`python` not found on Windows**: install Python 3.11+ from python.org with
  "Add python.exe to PATH", or use `py -3`.
- **Port 8000 busy**: stop the other process. The app has no "bind to all"
  switch by design.
- **Providers show as unconfigured**: `.env` is missing, or still contains
  placeholders. Paste real keys and restart.
- **GitHub 403 with a scope name**: the message names the missing scope. Add it
  to the token and restart.
- **Import error after editing**: run `python -m compileall backend` for a fast
  syntax check.
- **Stale profile or repository list**: use *Refetch from GitHub* or
  *Refresh index*; normal page loads use the local cache to save API calls.
