"""Background image providers for the poster studio.

Cloudflare Workers AI (``flux-1-schnell``) is tried first, then Pollinations.
Every provider has the same shape: ``generate()`` returns the image bytes plus
the provider name, or raises :class:`ImageProviderError` so the caller can fall
through without crashing the chat.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from backend import observability
from backend.config import get_settings
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

CLOUDFLARE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
POLLINATIONS_KEYED = "https://gen.pollinations.ai/image/{prompt}"
POLLINATIONS_KEYLESS = "https://image.pollinations.ai/prompt/{prompt}"

REQUEST_TIMEOUT_SECONDS = 60.0
MAX_ATTEMPTS = 3  # one try + two retries
BACKOFF_SECONDS = 0.7
#: Cloudflare flux-1-schnell only accepts a square request; the poster pipeline crops it.
CLOUDFLARE_SIZE = 1024


class ImageProviderError(RuntimeError):
    """An image backend could not produce usable image bytes."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class GeneratedImage:
    """One background image plus the backend that made it."""

    data: bytes
    provider: str
    content_type: str = "image/jpeg"


def _client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """Build the HTTP client (tests inject an ``httpx.MockTransport``)."""
    return httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=True, transport=transport)


def _image_type(data: bytes) -> str | None:
    """Return the MIME type for supported image signatures, else ``None``."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _validate(data: bytes, provider: str) -> GeneratedImage:
    """Reject empty or non-image payloads so the next provider can run."""
    if not data:
        raise ImageProviderError(f"{provider} returned an empty image")
    kind = _image_type(data)
    if not kind:
        raise ImageProviderError(f"{provider} returned bytes that are not an image")
    return GeneratedImage(data=data, provider=provider, content_type=kind)


def _status_error(provider: str, status: int, body: str = "") -> ImageProviderError:
    """Map an HTTP failure to a short, secret-free error."""
    detail = redact_secrets((body or "").strip())[:200]
    suffix = f": {detail}" if detail else ""
    if status in (401, 402, 403):
        return ImageProviderError(f"{provider} rejected the credentials (HTTP {status}){suffix}", retryable=False)
    if status == 429:
        return ImageProviderError(f"{provider} is rate limited (HTTP 429){suffix}")
    return ImageProviderError(f"{provider} failed (HTTP {status}){suffix}")


async def _cloudflare(prompt: str, width: int, height: int, seed: int | None,
                      transport: httpx.AsyncBaseTransport | None) -> GeneratedImage:
    """Generate through Cloudflare Workers AI and decode the base64 image."""
    settings = get_settings()
    if not settings.cloudflare_ready:
        raise ImageProviderError("Cloudflare Workers AI is not configured", retryable=False)
    url = CLOUDFLARE_API.format(account=settings.cloudflare_account_id, model=CLOUDFLARE_MODEL)
    # flux-1-schnell accepts only prompt + steps; width/height/seed are not supported.
    payload = {"prompt": prompt, "steps": 4}
    async with _client(transport) as client:
        response = await client.post(url, headers={"Authorization": f"Bearer {settings.cloudflare_api_token}"}, json=payload)
    if response.status_code >= 400:
        raise _status_error("Cloudflare", response.status_code, response.text)
    if response.headers.get("content-type", "").startswith("image/"):
        return _validate(response.content, "cloudflare")
    try:
        body = response.json()
    except ValueError as exc:
        raise ImageProviderError("Cloudflare returned an unreadable response") from exc
    result = body.get("result") if isinstance(body, dict) else None
    encoded = result.get("image") if isinstance(result, dict) else None
    if not encoded:
        errors = body.get("errors") if isinstance(body, dict) else None
        raise ImageProviderError("Cloudflare returned no image" + (f": {errors}" if errors else ""))
    try:
        data = base64.b64decode(encoded, validate=False)
    except (ValueError, TypeError) as exc:
        raise ImageProviderError("Cloudflare returned an invalid base64 image") from exc
    return _validate(data, "cloudflare")


async def _pollinations(prompt: str, width: int, height: int, seed: int | None,
                        transport: httpx.AsyncBaseTransport | None) -> GeneratedImage:
    """Generate through Pollinations; keyed API when a token exists, keyless otherwise."""
    settings = get_settings()
    encoded = quote(prompt[:1800], safe="")
    params: dict[str, str | int] = {
        "model": "flux",
        "width": max(256, min(width, 1536)),
        "height": max(256, min(height, 1920)),
        "nologo": "true",
    }
    if seed is not None:
        params["seed"] = int(seed)
    headers: dict[str, str] = {}
    if settings.pollinations_token:
        url = POLLINATIONS_KEYED.format(prompt=encoded)
        headers["Authorization"] = f"Bearer {settings.pollinations_token}"
    else:
        url = POLLINATIONS_KEYLESS.format(prompt=encoded)
    async with _client(transport) as client:
        response = await client.get(url, params=params, headers=headers)
    if response.status_code >= 400:
        raise _status_error("Pollinations", response.status_code, response.text)
    return _validate(response.content, "pollinations")


async def _with_retries(provider: str, call, *, transport: httpx.AsyncBaseTransport | None) -> GeneratedImage:
    """Run one provider with two retries and exponential backoff."""
    last: ImageProviderError | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            return await call(transport)
        except httpx.HTTPError as exc:
            last = ImageProviderError(f"{provider} network error: {redact_secrets(str(exc))}")
        except ImageProviderError as exc:
            last = exc
            if not exc.retryable:
                raise
        logger.info("image provider %s attempt %s failed: %s", provider, attempt + 1, last)
        if attempt + 1 < MAX_ATTEMPTS:
            await asyncio.sleep(BACKOFF_SECONDS * (2 ** attempt))
    assert last is not None
    raise ImageProviderError(f"{provider} failed after {MAX_ATTEMPTS} attempts: {last}") from last


async def generate(prompt: str, width: int = CLOUDFLARE_SIZE, height: int = CLOUDFLARE_SIZE,
                   seed: int | None = None, *,
                   transport: httpx.AsyncBaseTransport | None = None) -> GeneratedImage:
    """Generate one background image, trying each configured provider in order.

    Raises :class:`ImageProviderError` when every provider fails; callers turn
    that into ``{"ok": False, "error": ...}`` instead of failing the request.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        raise ImageProviderError("The image prompt is empty")
    settings = get_settings()
    providers = []
    if settings.cloudflare_ready:
        providers.append(("cloudflare", lambda t: _cloudflare(prompt, width, height, seed, t)))
    providers.append(("pollinations", lambda t: _pollinations(prompt, width, height, seed, t)))
    failures: list[str] = []
    for name, call in providers:
        label = "cloudflare-flux" if name == "cloudflare" else name
        started = time.perf_counter()
        try:
            image = await _with_retries(name, call, transport=transport)
        except ImageProviderError as exc:
            failures.append(str(exc))
            observability.log_api("IMAGE", label, status="FAILED", seconds=time.perf_counter() - started)
            logger.warning("image provider %s unavailable: %s", name, exc)
            continue
        observability.log_api("IMAGE", label, seconds=time.perf_counter() - started)
        return image
    raise ImageProviderError("No image provider could generate the poster. " + " | ".join(failures))
