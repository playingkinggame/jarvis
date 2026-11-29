# Security model

GitPilot AI runs on the owner's machine and holds their GitHub and LLM
credentials. The design assumes the network is untrusted and the local disk is
private.

## Secrets

- Credentials come from `.env` only. `.env` is git-ignored, never read by the
  frontend, never included in a prompt, never logged and never committed.
- Placeholder values shipped in `.env.example` are treated as unset, so copying
  the example file does not produce confusing 401s.
- Log records pass through a redaction filter. Action inputs and results, SSE
  messages, memory values and error details are redacted before storage.
- Memory rejects values that look like credentials (private key blocks, AWS,
  GitHub, Groq, Google, OpenAI, Slack, Stripe patterns, hard-coded credential
  assignments) with HTTP 400.
- The GitHub client sends the token in an `Authorization` header. The publisher
  passes it per `git` command; it is never written into a remote URL.
- `/api/status` and `/api/settings` expose booleans, provider names and model
  names only — never keys.

## Local-only binding

The server binds to `127.0.0.1` by default and has no "bind to all interfaces"
switch. Webhook reception assumes a local tunnel; when `WEBHOOK_SECRET` is set,
the HMAC signature is verified in constant time before anything is published.
Payloads above 1 MB are rejected.

## Sensitive files

`backend/pipeline/sensitive.py` blocks:

- `.env` and `.env.*` (except `.env.example`, `.env.sample`, `.env.template`)
- SSH and TLS private keys, keystores, `.p12`/`.pfx`/`.ppk`
- credential JSON, service-account and OAuth client-secret files
- `.npmrc`, `.pypirc`, `.netrc`, `.git-credentials`, `.htpasswd`
- databases (`.db`, `.sqlite`, `.sqlite3`, `.kdbx`), logs and personal-data JSON

Content rules catch private key blocks, cloud/API token formats and hard-coded
credential assignments. A blocked file is never read into a prompt, never
listed to the model with contents, and never included in a commit plan.

## Write safety

- `DRY_RUN=true` (default) simulates every `write` tool. GitHub calls are not
  made, and the publisher prepares commits but does not push.
- `destructive` tools always pause for an explicit confirmation, independent of
  `DRY_RUN`. Rejecting returns control to the model with an instruction not to
  retry unasked.
- The agent loop is bounded by `MAX_AGENT_TOOL_CALLS`, so a model cannot loop
  indefinitely.
- The publisher uses fixed `git` argument lists (never shell strings), never
  force-pushes, never rewrites history, and refuses to write blocked paths.
- Repository deletion, visibility changes, branch/tag deletion, merges,
  collaborator removal and package-version deletion are all marked destructive.

## HTTP surface

- Security headers on every response: `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`,
  `Cache-Control: no-store`.
- Unexpected exceptions return a generic 500; details stay in the rotating log.
- Uploads stream to disk with a size cap, validate the archive name, and reject
  members that escape the destination directory.
- Memory deletion, chat clearing, action purge and index clearing require an
  explicit `confirm=true`, because they discard local data.

## Limitations

- The API has no authentication of its own; loopback binding is the boundary.
  Anyone who can run processes as this user can call it directly.
- The SQLite database is unencrypted. Full-disk encryption is the recommended
  control.
- Outbound webhooks are verified inbound only; GitPilot AI does not sign
  outbound requests.
- Local models are not supported; the router speaks to Groq and Gemini only.
