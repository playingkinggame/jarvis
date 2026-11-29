# API reference

Base URL: `http://127.0.0.1:8000`. All responses are JSON except `/api/events`
(Server-Sent Events) and `/` (the SPA). Errors use
`{"detail": "...", "code": "..."}`; GitHub failures carry the same shape and a
`X-Required-Scope` header when a scope is missing.

Interactive docs: `GET /api/docs` (Swagger) and `GET /api/openapi.json`.

## Status and settings

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Liveness |
| GET | `/api/status` | Version, uptime, dry-run, providers, DB, action count |
| GET | `/api/settings` | Runtime toggles, provider list (no secrets) |
| PATCH | `/api/settings` | `dry_run`, `auto_approve`, `owner_name`, `owner_bio` |
| POST | `/api/settings/github/check` | Token scopes and rate limit |
| GET | `/api/settings/apps` | App installations and OAuth grants |

`PATCH /api/settings` changes the running process only; restart restores
`.env` values.

## Chat

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/chat` | One assistant turn: `{messages, session_id, project_path?}` |
| POST | `/api/chat/confirmations/{id}?session_id=…` | `{approve: true|false}` |

`messages` accepts `user`/`assistant` entries only; the server owns system and
tool messages. The response includes `session_id`, `reply`, `provider`,
`model`, `tool_calls` and an optional `pending_confirmation`. A pending
destructive action must be approved or rejected before the turn continues.

## Repositories and search

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/repos` | `visibility`, `page`, `per_page`, `query` |
| GET | `/api/repos/index` | Search the local index (`query`, `language`, `private`, `archived`) |
| POST | `/api/repos/index/refresh` | Refresh from GitHub (`limit`) |
| GET | `/api/repos/index/stats` | Counts and languages |
| DELETE | `/api/repos/index?confirm=true` | Clear the local index |
| GET | `/api/repos/{owner}/{repo}` | Metadata, settings, topics, languages |
| GET | `…/branches` | Branches with head SHAs |
| GET | `…/pulls` | Pull requests (`state`, `limit`) |
| GET | `…/pulls/{number}` | Pull request plus changed files |
| GET | `…/issues` | Issues (pull requests excluded) |
| GET | `…/releases` | Releases |
| GET | `…/actions/runs` | GitHub Actions runs |
| GET | `…/collaborators` | Users with access |
| GET | `…/webhooks` | Hooks (URLs and events, never secrets) |
| GET | `…/security` | Dependabot, code scanning, secret scanning |
| GET | `…/stats` | Traffic statistics (needs push access) |
| GET | `/api/search?q=` | Combined repository, issue and user search |
| GET | `/api/search/repos`, `/code`, `/issues` | Typed GitHub search |

`GET /api/repos` falls back to the local index when `GITHUB_TOKEN` is unset, so
the page renders offline.

## Publishing and uploads

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/upload` | Multipart zip; returns `upload_id` |
| POST | `/api/publish/auto` | Preview from `folder_path` or `upload_id` |
| POST | `/api/publish/manual` | Preview with explicit `fields` |
| POST | `/api/publish/suggest` | Suggest one field without applying it |
| POST | `/api/publish/approve` | Push an approved job |
| GET | `/api/publish/jobs/{job_id}` | Job state |

Previews list sensitive files, duplicate warnings and a commit plan. Approval
is required unless `AUTO_APPROVE=true`; `DRY_RUN=true` prepares commits and
marks the job simulated.

## Local projects and the folder browser

All routes are loopback-only. Folder paths are resolved, symlinks are followed
and the result must stay inside `ALLOWED_ROOTS` (default: the user's home plus
every drive). `..` traversal and null bytes are rejected. File contents are
never read or returned by the browser.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/fs/roots` | Drives, home/Desktop/Documents shortcuts, recent projects |
| GET | `/api/fs/list?path=&show_hidden=&limit=` | Sub-folders with git/GitHub badges; no files |
| POST | `/api/fs/native-dialog` | Native OS folder picker when a desktop session exists |
| POST | `/api/projects/attach` | `{path}` → inspect a folder, return `state`, `repo`, `changed`, `project_id` |
| GET | `/api/projects/recent` | Linked folders with last push |
| GET | `/api/projects/{project_id}` | Re-inspect an attached folder |
| POST | `/api/projects/{project_id}/preview` | Build a publish/update plan (no git writes) |
| POST | `/api/projects/{project_id}/publish` | `{job_id, files?, commit_message?, create_pr?}` — approve and run |
| GET | `/api/projects/plans/{job_id}` | Stored plan plus job status |
| GET | `/api/projects/{project_id}/last-push` | Last recorded commit/branch/push time |
| DELETE | `/api/projects/{project_id}/link?confirm=true` | Forget the local link (repository is not deleted) |

`project_id` is `p_` + URL-safe base64 of the absolute path; a numeric link id
is accepted for recent projects. Attach states are `new`, `linked_clean`,
`linked_dirty`, `linked_behind`, `diverged` and `invalid`. Preview bodies accept
`mode` (`auto`/`manual`), `branch`, `commit_message`, `files` (checkboxes),
`repo_name`, `description`, `visibility`, `topics`, `license`, `create_pr` and
`link_existing`. Pushes publish `project` SSE events; `behind`/`diverged`
histories are refused and no force-push exists.

## Profile

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/profile` | Cached snapshot; `refresh=true` refetches |
| DELETE | `/api/profile` | Drop the cache |

## Memory, actions and events

| Method | Path | Purpose |
| --- | --- | --- |
| GET/PUT | `/api/memory` | List or upsert `{key, value}` |
| DELETE | `/api/memory/{key}` | Delete one entry |
| GET | `/api/memory/search?q=` | Memories, actions and index in one result |
| GET | `/api/memory/context?q=` | Prompt context preview |
| GET | `/api/memory/stats` | Memory, index, action and summary counts |
| GET | `/api/memory/chat/{session_id}` | Persisted turns |
| DELETE | `/api/memory/chat/{session_id}?confirm=true` | Clear a session |
| GET | `/api/memory/summaries` | Stored summaries |
| POST | `/api/memory/summaries?period=daily|weekly` | Generate or reuse one |
| GET | `/api/memory/summaries/{period}/{period_key}` | Read one |
| GET | `/api/actions` | Filtered history: `limit`, `offset`, `query`, `repo`, `risk`, `success`, `since` |
| GET | `/api/actions/stats?days=30` | Aggregates |
| GET | `/api/actions/{id}` | One action |
| DELETE | `/api/actions?days=180&confirm=true` | Purge old rows |
| GET | `/api/events` | SSE stream (`text/event-stream`) |
| GET | `/api/events/recent` | Buffered events |
| POST | `/api/webhook/github` | GitHub delivery receiver |

Memory values that look like credentials are rejected with 400. Every stored
value is redacted before it is written.

## Example calls

```bash
curl http://127.0.0.1:8000/api/status

curl -X PUT http://127.0.0.1:8000/api/memory \
  -H "Content-Type: application/json" \
  -d '{"key":"style.commit","value":"conventional commits"}'

curl -X POST "http://127.0.0.1:8000/api/publish/auto" \
  -H "Content-Type: application/json" \
  -d '{"folder_path":"C:/code/demo"}'

curl -X POST http://127.0.0.1:8000/api/publish/approve \
  -H "Content-Type: application/json" \
  -d '{"job_id":"…","create_repo":true,"update_existing":false}'

curl -N http://127.0.0.1:8000/api/events
```
