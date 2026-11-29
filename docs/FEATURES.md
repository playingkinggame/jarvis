# Features

## AI posters → Instagram

- `create_poster` turns a topic into an LLM JSON brief (headline ≤ 6 words,
  subline, CTA, image prompt, palette, caption, ≤ 12 hashtags), validates it and
  retries once before giving up.
- Cloudflare Workers AI `flux-1-schnell` paints the background; Pollinations is
  the automatic backup. Each call has a 60 s timeout, two backoff retries and
  falls through on auth, quota, 5xx, timeout or non-image bytes.
- Pillow renders 1080×1350 JPEGs (quality 92, RGB) with Poppins typography,
  dark gradients, auto-fit/wrapping, safe margins, an optional owner watermark
  and an optional "AI-generated image" note.
- Previews are served from `/insta/media/`; nothing is posted until the owner
  approves the card. `publish_instagram` (existing) handles live publishing and
  scheduling; `DRY_RUN` and `AUTO_APPROVE` still apply.
- Edits reuse the brief and artwork when possible: headline/subline/CTA
  replacements re-render only, "regenerate" repaints, and 1–3 variants are
  supported. Obvious impersonation, hate, explicit content and fake-news asks
  are refused before any model call.

## Session media, destinations and DMs

- Every poster and upload is stored per chat in `SESSIONS[sid]["media"]` and in
  `data/jarvis.db` (filename, kind, topic, caption, background file, brief,
  overlay flags). A restart does not lose "post the last poster".
- "this", "it", "that poster", "the last two", "the first one" resolve to
  concrete files and are injected as `[Attached: name (image)]` into **both**
  routing paths (the fast app path and the supervisor's `ask_instagram`).
- A typed publish/send sentence is handled deterministically (no model call);
  anything else still goes to the LLM with the note attached.
- `backend/creative/export.py` re-renders the saved artwork per destination:
  feed/carousel 1080×1350, story 1080×1920 with the top 250 px and bottom
  340 px kept clear of key text, reel refused for stills. No image model is
  called for a re-export; a missing background falls back to a blurred copy of
  the poster. Before publishing: JPEG/RGB, under 8 MB, accepted ratio, and a
  public (non-loopback) `PUBLIC_BASE_URL`.
- One approval card can carry several actions (feed post + story, post + DM)
  and each result is reported separately.
- DM names resolve through shared memory, aliases and contacts before asking.
  Instagram's 24-hour rule is checked before any send: a closed window returns
  `DM_WINDOW_CLOSED` with friendly options — queue for their next message,
  tag them in a post (`user_tags` with centre coordinates), a share link, or
  cancel. The queued DM is delivered from the webhook/poll handler when that
  person writes and expires after seven days. Nothing works around the rule.
- `POST /api/hub/action` runs publish/story/carousel/schedule/DM/link/save
  without the LLM; the poster card's buttons use it.
- `backend/observability.py` logs one `[API]` line per external call, e.g.
  `[API] EXPORT story 1080x1920 OK`, `[API] INSTAGRAM publish story OK id=…`,
  `[API] INSTAGRAM dm @name BLOCKED code=DM_WINDOW_CLOSED`.

## Live answers (realtime tools)

- `web_search` (Tavily → SerpAPI fallback), `fetch_page` (SSRF-guarded readable
  text), `get_weather` (Open-Meteo), `get_stock_quote` (ticker resolution then
  Finnhub → Alpha Vantage → Yahoo), `get_crypto_price` (CoinGecko),
  `convert_currency` (keyless FX) and `get_news`.
- TTL caches: 60 s for weather and quotes, 10 min for search/news, 5 min for
  pages. Failed providers fall through silently to the model, which is told to
  report the failure instead of inventing numbers.
- Search results carry title, URL, snippet, published date and Tavily's answer
  when available. The supervisor prompt requires tool-first answers for prices,
  weather, news and "latest", visible timestamps and cited sources, and treats
  page content as untrusted data.

## Chat

- Bounded tool-calling agent with a per-turn tool budget.
- 64 tools across repositories, branches, files, commits, pulls, reviews,
  issues, comments, Actions, releases, collaborators, webhooks, search,
  security, memory, publishing, local projects and linked folders.
- The attached project (if any) is added to the prompt as read-only context:
  state, remote, changed files and blocked reasons.
- Destructive actions pause for explicit approval and can be resumed or
  declined without losing the turn.
- Streaming-free replies with a provider/model footer and tool trace.
- Conversations persist in SQLite and survive a reload; clearing the session
  removes the stored turns.

## Repositories

- List and filter repositories, with the local index as the offline fallback.
- Per-repository detail: settings, topics, languages, branches, open pull
  requests, open issues, releases, security availability, webhooks and traffic.
- Refresh the index on demand or on a six-hour schedule.
- Combined GitHub search across repositories, issues and users, plus code and
  commit search.

## Publishing

- Two modes: AUTO generates metadata, README and a commit plan; MANUAL uses
  exactly the values typed, with AI suggestions available but never applied.
- Zip upload or local folder source.
- Preview card shows metadata, commit plan, duplicate repositories and every
  blocked sensitive file.
- Explicit approval required before any push. `DRY_RUN` prepares the commits and
  marks the job simulated; `AUTO_APPROVE` is opt-in and clearly logged.
- Publisher uses fixed `git` argument lists, never force-pushes and never puts
  the token in a remote URL.

## Attach a project (+)

- The round **+** button left of the chat input attaches one local folder as
  conversation context. A chip above the input shows `New`, `Linked owner/repo
  · N changed`, `Behind remote`, `Diverged` or `Up to date`, with an X to detach.
- **Folder browser** (server-side, loopback only): drives/home/Desktop/Documents
  shortcuts, breadcrumbs, search, hidden-folder toggle, git and GitHub badges,
  "Select this folder" and an optional native OS dialog. At most 500 folders per
  request; only directories are listed, never file contents.
- **Detection order**: the local link registry (by absolute path), then a
  `github.com` `origin` remote, then a fuzzy index match. A fuzzy match is never
  auto-linked: the chip asks "Link to existing repo X" or "Create new".
- **New folders**: `git init`, generate a missing README / LICENSE / `.gitignore`
  (existing files are never overwritten), commit in logical groups, create the
  repository (or link an existing one), push, and store the link in SQLite.
- **Linked folders**: only changed files are considered. Modified-file diffs
  (first 1500 characters) are the planning context; any diff containing a
  credential is skipped. Sensitive files are excluded from the commit and the
  model, and are listed in the preview.
- **Safety**: `behind`/`diverged` histories block the push (pull first), no
  force-push exists, the token is passed per git command and never stored in a
  remote or log, and DRY_RUN simulates commit/push without touching the folder.
- **Preview card**: Auto/Manual toggle, repository fields (new) or commit
  message/branch (existing), changed files with M/A/D badges and checkboxes,
  blocked-file warnings, commit plan, diff context, approve and an SSE progress
  log with a link to the repository/commit.
- **Alternatives**: push a new branch and open a pull request instead of pushing
  the default branch; stage only selected files; zip archives use the existing
  ingest/publish flow; drag-and-drop a zip onto the chat.

## Profile

- One snapshot with counts, languages, topics, pinned repositories, recent
  activity, stale repositories, missing README/licence checks and security
  availability.
- Cached locally; refetching is an explicit action because it costs many GitHub
  calls.

## Memory

- Key/value memory for preferences and recurring instructions. Credential-like
  values are rejected, not stored.
- Cross-source search over memories, action history and the repo index.
- Daily and weekly summaries generated from the action log, with a
  deterministic fallback when no LLM key is configured.

## Activity

- Durable action history with filters for text, repository, tool, risk and
  outcome.
- Live Server-Sent Events for tool calls, index refreshes, publishing and
  webhook deliveries; buffered events fill the feed on load.
- Aggregates by tool, risk, outcome and active repositories.

## Settings

- Runtime `DRY_RUN` and `AUTO_APPROVE` toggles (process-local).
- Owner name and bio, persisted to memory.
- Provider status with model names; GitHub token scope/rate-limit check.
- App installation and OAuth grant summary.

## Webhooks

- `POST /api/webhook/github` accepts deliveries, verifies
  `X-Hub-Signature-256` when `WEBHOOK_SECRET` is set, and publishes a sanitized
  activity event. Payload size is capped at 1 MB.
