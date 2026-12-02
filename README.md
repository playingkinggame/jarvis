# JARVIS

One window for all your apps. Chat with JARVIS in the main window, or open **Instagram** and **GitHub** from the sidebar.
LinkedIn and X are reserved in the sidebar for later.

```
http://127.0.0.1:8000/          JARVIS: chat + sidebar + activity & memory
http://127.0.0.1:8000/github/   the GitHub app (full UI, also opens inside JARVIS)
http://127.0.0.1:8000/insta/    the Instagram app (full UI, also opens inside JARVIS)
```

## Start
```
python tools/merge_env.py --insta ../old-insta/.env --github ../old-github/.env   # one time: merge your two old .env files
run.bat            # Windows   (run.sh on Mac/Linux: creates .venv, installs, starts)
```
No old files? Copy `.env.example` to `.env`, add your keys, run `python main.py`. Keep `DRY_RUN=true` until you trust it:
every write (post, DM, push, merge, delete) is then only simulated.

## How the chat decides what to do
| You say | What happens |
|---|---|
| "show my repos", "DM sooraj hi" (one app clearly involved) | goes straight to that app's own agent |
| "post this photo and open an issue about it" (two apps) | a small supervisor model calls each app's agent in turn |
| "hello", "what did you do today?" | JARVIS answers itself (memory + activity from all apps) |
| "make a poster about Diwali safety tips", "weather in Chennai", "TCS share price", "latest news on ISRO" | the hub supervisor: poster studio or the live-data tools |
| "yes" / "do it" | goes to the app you were just talking to |

Dangerous GitHub actions (delete repo, merge, ...) show an **Approve / Reject** card in the chat.
Attach images, video, audio or PDF with the **+** menu (used by Instagram posts and DMs).

## Posters and live answers
Ask for a poster ("Make a poster about Diwali safety tips", "design a flyer for our Sunday run") and JARVIS writes the copy, paints a background and renders real typography at 1080x1350. It shows the preview and asks **Post it?**; say "post it" to get the **Approve / Reject** card, and only Approve publishes through the Instagram app. Edits work too: "change the headline to Celebrate safely", "make it darker", "regenerate". With `variants=2` or 3 you get alternatives. `DRY_RUN=true` simulates the publish; `AI_LABEL_DEFAULT=true` adds an "AI-generated image" note.

## "Post this", stories, carousels and DMs
Every poster (and every file you attach) is remembered per chat, in memory and in `data/jarvis.db`, so it survives a restart. After a preview you can just say:

| You say | What happens |
|---|---|
| "post this", "post it as a story", "make it a carousel with the last two" | the saved artwork is re-rendered at the right size (1080×1350 feed/carousel, 1080×1920 story with Instagram's UI safe zones), then one **Approve** card |
| "send it to yathin", "post it and also send it to yathin" | the name is resolved from shared memory/contacts instead of asking; one card can hold the post *and* the DM |
| "schedule it tomorrow 6pm" | passes `when` to the Instagram app's existing scheduler |

The poster card has real buttons (**Post, Story, Carousel, Send to…, Schedule, Regenerate, Edit headline, Download**). They call `POST /api/hub/action` directly, so they cost no tokens, cannot hit a rate limit and cannot lose the poster. Replies that contain markdown image text are turned into the same preview card.

Instagram only permits a DM within 24 hours of that person's last message to you. Instead of the raw API error, JARVIS explains the rule and offers to queue the message (sent automatically when they next write, 7-day expiry), tag them in a post instead, or give you a share link. Nothing bypasses the rule.

Backgrounds use Cloudflare Workers AI first and Pollinations as the backup, so posters still work with no Cloudflare key. Live questions (weather, stocks, crypto, currency, news, general web search) call real tools, show the data timestamp and cite sources; page/search content is treated as untrusted. Times use `TIMEZONE` (IST by default).

| Variable | What it enables | Where to get it |
|---|---|---|
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | Primary poster art (flux-1-schnell) | Cloudflare dashboard → Workers & Pages → Account details; My Profile → API Tokens (Workers AI: Read) |
| `POLLINATIONS_TOKEN` | Optional faster Pollinations tier (keyless fallback otherwise) | <https://pollinations.ai> |
| `TAVILY_API_KEY` | Web search + news (tried first) | <https://app.tavily.com/home> |
| `SERPAPI_API_KEY` | Search fallback when Tavily is missing or out of quota | <https://serpapi.com/manage-api-key> |
| `FINNHUB_API_KEY` / `ALPHAVANTAGE_API_KEY` | Preferred stock quotes (Yahoo needs no key) | <https://finnhub.io/register>, <https://www.alphavantage.co/support/#api-key> |
| `DEFAULT_LOCATION`, `TIMEZONE` | "What's the weather?" default city and local times | any city / IANA zone |

Weather (Open-Meteo), crypto (CoinGecko), currency (open.er-api.com) and Yahoo quotes work without any key. A missing key disables only that provider; `/api/hub/status` lists what is ready.

More prompts: "What's the weather in Ambattur tomorrow?", "TCS share price?", "Bitcoin price", "Convert 50 USD to INR", "Latest news on ISRO", "Search the web for Python 3.13 changes and cite the source".

## Attach a local project in the JARVIS chat
The **+** button next to the input offers three choices: media, **Attach project folder** and **Upload project .zip**.
The folder browser (shortcuts, breadcrumbs, sub-folders, recent projects, native OS dialog) is served by the GitHub app and only lists folder metadata: the hub never reads file contents, and the server still validates every path against `ALLOWED_ROOTS`.
The attached project shows as a chip above the input (new · N changed · up to date) and is remembered in this browser, so you can then say “push my changes” or “publish this folder as a new repo”.
The hub routes those words to GitHub, passes `project_path` to the agent, and a publish/push still waits for **Approve** on the card (with an “Open full Publish page” button that opens the GitHub view in the sidebar).

## Layout
```
main.py            starts everything          hub/        sidebar UI, chat brain, routing, hub memory
backend/ static/   GitHub app (unchanged)     instagram/  Instagram app (now a package)
backend/creative/  poster brief, image providers, Pillow typography, destination exports
backend/observability.py  one [API] line per external call (no secrets, no captions)
backend/realtime/  search, page fetch, weather, quotes, crypto, FX, news
assets/fonts/      Poppins (SIL Open Font License) used by the poster renderer
data/              databases + Instagram json (git-ignored)      tools/merge_env.py   env helper
```
Groq -> Gemini fallback is shared: both apps use the GitHub app's LLM router.

## Public URLs (only if you use a tunnel)
Through a tunnel (ngrok, cloudflared) only these are reachable, everything else returns 403:
`/insta/media/*` (Instagram downloads your images), `/insta/webhook` (Meta), `/github/api/webhook/*` (GitHub, signed).
Set `PUBLIC_BASE_URL` to the tunnel URL, and change the Meta webhook callback to `<url>/insta/webhook`.

## Your old data
Copy `gitpilot.db` into `data/` and the Instagram `*.json` files (memory, contacts, inbox, settings, scheduled) plus `uploads/` into `data/instagram/`.

## Add LinkedIn / X later
1. Build it as a package with its own FastAPI `app`, a small UI, and an async `chat(messages)` function (like `instagram/`).
2. In `hub/app.py`: mount it (`app.mount("/linkedin", ...)`), add it to the lifespan tuple.
3. In `hub/plugins.py`: add it to `APPS`, add keyword rules to `_RULES`, add a `run_linkedin()` to `RUNNERS`, add a line to `status()`.
4. In `hub/chat.py`: add an `ask_linkedin` tool. Add the public paths it needs (if any) to `_PUBLIC_PREFIXES`.

## Tests
`python -m pytest -q`  (all tests; network calls are mocked, no keys needed)

## Known limits
* Posters are AI art: check the preview before publishing, and never use them to impersonate someone or spread fake news (the generator refuses obvious cases).
* Live quotes are delayed and are not financial advice.
* Cross-app memory: the hub keeps its own facts; each app keeps its own too (shared brain is a next step).
* GitHub cards in the hub chat show the tool name and its logged summary; open the GitHub page for full detail.
* Instagram rules still apply: DMs only inside the 24h window; the official API cannot add music stickers.

## Voice (LiveKit)

Talk to JARVIS like Siri: the mic button in the chat bar turns voice on and off.
Everything you say becomes a normal chat message (same tools, memory and Approve buttons), and every
reply appears as text **and** is spoken. Typed messages are spoken too while voice is on.

**Set up once**

1. `pip install -r requirements.txt`
2. In LiveKit Cloud open your project, then **Settings > API keys**, and put the three values in `.env`:
   `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` (see `.env.example`).
3. Optional, better turn-taking: `python -m voice.agent download-files`
4. `python main.py`, hard-refresh the page, click the mic (or press **Ctrl+Space**), allow the microphone.

No agent deployment is needed: the worker starts with `python main.py` and runs on this PC
(log: `logs/voice-worker.log`). Without keys the mic button stays grey and nothing else changes.

**How it fits together**

```
mic -> LiveKit -> voice worker (speech-to-text) -> text -> JARVIS chat in your browser tab
                                                              |
speakers <- LiveKit <- voice worker (text-to-speech) <- reply text
```

The worker never answers by itself; the JARVIS chat is the only brain. Risky actions (delete a repo,
publish, ...) still wait for a tap on the Approve card. Replies are shortened and cleaned for speech
(no links, IDs or markdown); the full text stays on screen.

Settings: `VOICE_STT`, `VOICE_TTS` (LiveKit Inference models, `provider/model[:voice]`), `VOICE_GREETING`
(empty = silent start), `VOICE_AUTOSTART=false` to start the worker yourself with `python -m voice.agent start`.
