"""Realtime knowledge tools: search, pages, weather, markets, currency and news.

Every function is async, returns ``{"ok": False, "error": ...}`` on failure and
never puts credentials in its output. Network access is injectable through an
``httpx`` transport so tests do not touch the internet.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import re
import socket
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote, urljoin, urlsplit
from zoneinfo import ZoneInfo

import httpx
from bs4 import BeautifulSoup

from backend.config import get_settings
from backend.realtime import cache
from backend.realtime.client import RealtimeError, now_iso, request_json
from backend.security import redact_secrets

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"
SERPAPI_URL = "https://serpapi.com/search.json"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FINNHUB_QUOTE_URL = "https://finnhub.io/api/v1/quote"
ALPHAVANTAGE_URL = "https://www.alphavantage.co/query"
COINGECKO_SIMPLE_URL = "https://api.coingecko.com/api/v3/simple/price"
COINGECKO_SEARCH_URL = "https://api.coingecko.com/api/v3/search"
FX_URL = "https://open.er-api.com/v6/latest/{base}"

PAGE_TIMEOUT = 20.0

#: Common company/coin shorthands so names resolve without a search round-trip.
_COMPANIES = {
    "reliance": "RELIANCE.NS", "reliance industries": "RELIANCE.NS", "ril": "RELIANCE.NS",
    "tcs": "TCS.NS", "tata consultancy": "TCS.NS", "tata consultancy services": "TCS.NS",
    "infosys": "INFY.NS", "infy": "INFY.NS", "wipro": "WIPRO.NS", "hcl": "HCLTECH.NS",
    "hcl tech": "HCLTECH.NS", "hdfc bank": "HDFCBANK.NS", "icici bank": "ICICIBANK.NS",
    "sbi": "SBIN.NS", "state bank of india": "SBIN.NS", "axis bank": "AXISBANK.NS",
    "kotak": "KOTAKBANK.NS", "kotak mahindra bank": "KOTAKBANK.NS", "bajaj finance": "BAJFINANCE.NS",
    "airtel": "BHARTIARTL.NS", "bharti airtel": "BHARTIARTL.NS", "itc": "ITC.NS",
    "l&t": "LT.NS", "larsen": "LT.NS", "larsen & toubro": "LT.NS", "adani enterprises": "ADANIENT.NS",
    "adani ports": "ADANIPORTS.NS", "tata motors": "TATAMOTORS.NS", "tata steel": "TATASTEEL.NS",
    "sun pharma": "SUNPHARMA.NS", "dr reddy": "DRREDDY.NS", "asian paints": "ASIANPAINT.NS",
    "maruti": "MARUTI.NS", "maruti suzuki": "MARUTI.NS", "mahindra": "M&M.NS",
    "ongc": "ONGC.NS", "ntpc": "NTPC.NS", "power grid": "POWERGRID.NS", "coal india": "COALINDIA.NS",
    "hindustan unilever": "HINDUNILVR.NS", "hul": "HINDUNILVR.NS", "nestle india": "NESTLEIND.NS",
    "titan": "TITAN.NS", "ultratech": "ULTRACEMCO.NS", "zomato": "ZOMATO.NS",
    "paytm": "PAYTM.NS", "dmart": "DMART.NS", "vedanta": "VEDL.NS",
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
    "amazon": "AMZN", "nvidia": "NVDA", "tesla": "TSLA", "meta": "META", "facebook": "META",
    "netflix": "NFLX", "intel": "INTC", "amd": "AMD", "berkshire hathaway": "BRK-B",
    "jpmorgan": "JPM", "disney": "DIS", "walmart": "WMT", "coca cola": "KO",
    "s&p 500": "^GSPC", "nasdaq": "^IXIC", "dow jones": "^DJI", "sensex": "^BSESN", "nifty": "^NSEI",
}
_COINS = {
    "btc": "bitcoin", "bitcoin": "bitcoin", "eth": "ethereum", "ethereum": "ethereum",
    "sol": "solana", "solana": "solana", "doge": "dogecoin", "dogecoin": "dogecoin",
    "ada": "cardano", "cardano": "cardano", "xrp": "ripple", "ripple": "ripple",
    "bnb": "binancecoin", "binance": "binancecoin", "polkadot": "polkadot", "dot": "polkadot",
    "matic": "matic-network", "polygon": "matic-network", "shib": "shiba-inu",
    "litecoin": "litecoin", "ltc": "litecoin", "tron": "tron", "trx": "tron",
    "avalanche": "avalanche-2", "avax": "avalanche-2", "chainlink": "chainlink", "link": "chainlink",
}
_WEATHER = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
    61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain", 67: "Freezing rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 77: "Snow grains", 80: "Rain showers",
    81: "Rain showers", 82: "Violent rain showers", 85: "Snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with hail",
}
_BROWSER_HEADERS = {"Accept": "*/*", "Accept-Language": "en-IN,en;q=0.9"}
_BLOCKED_HOSTS = {"localhost", "metadata.google.internal", "metadata", "instance-data"}
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa", ".lan")


# --------------------------------------------------------------------------- helpers
def _ok(**values: Any) -> dict:
    return {"ok": True, **values}


def _fail(error: str) -> dict:
    return {"ok": False, "error": redact_secrets(error)[:700]}


def _clean(value: object, limit: int = 200) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def local_time_text() -> str:
    """Current time in the configured owner timezone (IST by default)."""
    try:
        zone = ZoneInfo(get_settings().timezone or "Asia/Kolkata")
    except Exception:
        zone = timezone.utc
    return datetime.now(zone).strftime("%A, %d %B %Y, %I:%M %p %Z")


def _iso(ts: float | int | None) -> str | None:
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).replace(microsecond=0).isoformat()
    except (ValueError, OSError, OverflowError):
        return None


def _num(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- SSRF guard
def _ip_is_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Reject loopback, private, link-local, reserved and metadata addresses."""
    if any((ip.is_private, ip.is_loopback, ip.is_link_local, ip.is_reserved,
            ip.is_multicast, ip.is_unspecified)):
        return False
    if ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10"):
        return False
    if ip.version == 6 and ip.ipv4_mapped and not _ip_is_public(ip.ipv4_mapped):
        return False
    return True


async def validate_public_url(url: str) -> str:
    """Validate a user-supplied URL for SSRF safety and return it normalised."""
    url = (url or "").strip()
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise RealtimeError("Only http:// and https:// links can be fetched.")
    if not parsed.hostname:
        raise RealtimeError("That link has no hostname.")
    if parsed.username or parsed.password:
        raise RealtimeError("Links with embedded credentials are not allowed.")
    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_HOSTS or host.endswith(_BLOCKED_SUFFIXES):
        raise RealtimeError("That address is private; only public web pages can be fetched.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _ip_is_public(literal):
            raise RealtimeError("That address is private; only public web pages can be fetched.")
        return url
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RealtimeError(f"Could not resolve {host}.") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise RealtimeError(f"Could not resolve {host}.")
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address.split("%")[0])
        except ValueError as exc:
            raise RealtimeError("The link resolved to an invalid address.") from exc
        if not _ip_is_public(ip):
            raise RealtimeError("That link points inside a private network; it cannot be fetched.")
    return url


def _readable_text(html: str) -> tuple[str, str]:
    """Strip chrome from HTML and return ``(title, text)``."""
    soup = BeautifulSoup(html, "html.parser")
    title = _clean(soup.title.string if soup.title and soup.title.string else "", 200)
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside",
                     "form", "svg", "iframe", "button"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    raw = root.get_text("\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    text = "\n".join(line for line in lines if line)
    return title, text


# --------------------------------------------------------------------------- web search
def _tavily_result(payload: dict, query: str, topic: str) -> dict:
    """Normalise a Tavily response."""
    results = []
    for item in payload.get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        results.append({
            "title": _clean(item.get("title") or item["url"], 200),
            "url": item["url"],
            "snippet": _clean(item.get("content") or item.get("raw_content") or "", 700),
            "published": _clean(item.get("published_date") or "", 40) or None,
        })
    answer = _clean(payload.get("answer") or "", 2000) or None
    return _ok(provider="tavily", query=query, topic=topic, answer=answer, results=results, fetched_at=now_iso())


def _serpapi_result(payload: dict, query: str, topic: str) -> dict:
    """Normalise a SerpAPI Google (news) response."""
    rows = payload.get("news_results") if topic == "news" else payload.get("organic_results")
    results = []
    for item in rows or []:
        if not isinstance(item, dict):
            continue
        link = item.get("link") or item.get("url")
        if not link:
            continue
        source = item.get("source")
        if isinstance(source, dict):
            source = source.get("name")
        results.append({
            "title": _clean(item.get("title") or link, 200),
            "url": link,
            "snippet": _clean(item.get("snippet") or item.get("description") or "", 700),
            "published": _clean(item.get("date") or "", 60) or None,
            "source": _clean(source or "", 80) or None,
        })
    return _ok(provider="serpapi", query=query, topic=topic, answer=None, results=results, fetched_at=now_iso())


async def web_search(query: str, max_results: int = 5, topic: str = "general", *,
                     transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Search the web with Tavily, transparently falling back to SerpAPI."""
    query = _clean(query, 400)
    if not query:
        return _fail("What should I search for?")
    topic = "news" if str(topic).lower() == "news" else "general"
    try:
        limit = max(1, min(int(max_results or 5), 10))
    except (TypeError, ValueError):
        limit = 5
    kind = "news" if topic == "news" else "search"
    key = f"{topic}:{limit}:{query.lower()}"
    cached = cache.get(kind, key)
    if cached is not None:
        return cached
    settings = get_settings()
    failures: list[str] = []
    if settings.tavily_api_key:
        try:
            payload = await request_json(
                "POST", TAVILY_URL, json_body={"query": query, "max_results": limit,
                                               "include_answer": True, "topic": topic},
                headers={"Authorization": f"Bearer {settings.tavily_api_key}"}, transport=transport,
            )
            result = _tavily_result(payload, query, topic)
            if result["results"] or result["answer"]:
                cache.put(kind, key, result)
                return result
            failures.append("Tavily returned no results")
        except RealtimeError as exc:
            failures.append(f"Tavily: {exc}")
            logger.info("tavily search failed: %s", redact_secrets(str(exc)))
    if settings.serpapi_api_key:
        try:
            payload = await request_json(
                "GET", SERPAPI_URL,
                params={"engine": "google_news" if topic == "news" else "google", "q": query,
                        "num": limit, "api_key": settings.serpapi_api_key},
                transport=transport,
            )
            result = _serpapi_result(payload, query, topic)
            if result["results"]:
                cache.put(kind, key, result)
                return result
            failures.append("SerpAPI returned no results")
        except RealtimeError as exc:
            failures.append(f"SerpAPI: {exc}")
            logger.info("serpapi search failed: %s", redact_secrets(str(exc)))
    if not failures:
        return _fail("Web search isn't configured. Add TAVILY_API_KEY or SERPAPI_API_KEY to .env.")
    return _fail("Web search failed. " + " | ".join(failures))


async def get_news(topic: str, max_results: int = 5, *,
                   transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Latest headlines for a topic, through the news search mode."""
    result = await web_search(topic, max_results=max_results, topic="news", transport=transport)
    if result.get("ok"):
        result["kind"] = "news"
    return result


# --------------------------------------------------------------------------- page fetch
async def fetch_page(url: str, max_chars: int = 8000, *,
                     transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Fetch a public page and return readable text (scripts/nav stripped)."""
    try:
        limit = max(500, min(int(max_chars or 8000), 12000))
    except (TypeError, ValueError):
        limit = 8000
    try:
        current = await validate_public_url(url)
    except RealtimeError as exc:
        return _fail(str(exc))
    cached = cache.get("page", current)
    if cached is not None:
        return {**cached, "cached": True}
    try:
        for _ in range(4):
            async with httpx.AsyncClient(timeout=PAGE_TIMEOUT, follow_redirects=False,
                                         transport=transport) as client:
                async with client.stream("GET", current, headers=_BROWSER_HEADERS) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            return _fail("The page redirected without a destination.")
                        current = urljoin(str(response.url), location)
                        await validate_public_url(current)
                        continue
                    if response.status_code >= 400:
                        return _fail(f"The page returned HTTP {response.status_code}.")
                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if content_type and content_type not in ("text/html", "application/xhtml+xml", "text/plain"):
                        return _fail(f"That link is {content_type}, not a readable web page.")
                    chunks, total, clipped = [], 0, False
                    async for chunk in response.aiter_bytes():
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > 2_000_000:
                            clipped = True
                            break
                    encoding = response.encoding or "utf-8"
                    html = b"".join(chunks).decode(encoding, errors="replace")
                    final_url = str(response.url)
                    break
        else:
            return _fail("Too many redirects.")
    except RealtimeError as exc:
        return _fail(str(exc))
    except httpx.HTTPError as exc:
        return _fail(f"Could not load the page: {exc}")
    if content_type == "text/plain":
        title, text = "", re.sub(r"\n{3,}", "\n\n", html).strip()
    else:
        title, text = _readable_text(html)
    if not text:
        return _fail("The page had no readable text (it may need JavaScript).")
    truncated = len(text) > limit
    result = _ok(url=final_url, title=title, text=text[:limit], truncated=truncated,
                 download_truncated=clipped, fetched_at=now_iso())
    cache.put("page", current, result)
    return result


# --------------------------------------------------------------------------- weather
async def geocode(location: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Resolve a place name with Open-Meteo's keyless geocoder."""
    payload = await request_json("GET", GEOCODE_URL,
                                 params={"name": location, "count": 1, "language": "en", "format": "json"},
                                 transport=transport)
    places = payload.get("results") or []
    if not places:
        raise RealtimeError(f"I couldn't find a place called '{location}'.")
    place = places[0]
    return {
        "name": _clean(place.get("name"), 80),
        "admin": _clean(place.get("admin1"), 80),
        "country": _clean(place.get("country"), 80),
        "latitude": place.get("latitude"),
        "longitude": place.get("longitude"),
        "timezone": _clean(place.get("timezone"), 60) or "auto",
    }


async def get_weather(location: str = "", days: int = 3, *,
                      transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Current conditions plus a short daily forecast from Open-Meteo."""
    location = _clean(location, 120) or get_settings().default_location
    if not location:
        return _fail("Which city should I check? Set DEFAULT_LOCATION in .env to make that the default.")
    try:
        forecast_days = max(1, min(int(days or 3), 7))
    except (TypeError, ValueError):
        forecast_days = 3
    key = f"{location.lower()}:{forecast_days}"
    cached = cache.get("weather", key)
    if cached is not None:
        return cached
    try:
        place = await geocode(location, transport=transport)
        payload = await request_json(
            "GET", FORECAST_URL,
            params={"latitude": place["latitude"], "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                               "precipitation_probability,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                             "precipitation_probability_max,wind_speed_10m_max",
                    "timezone": "auto", "forecast_days": forecast_days,
                    "temperature_unit": "celsius", "wind_speed_unit": "kmh", "precipitation_unit": "mm"},
            transport=transport)
    except RealtimeError as exc:
        return _fail(str(exc))
    current = payload.get("current") or {}
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    forecast = []
    for index, date in enumerate(dates[:forecast_days]):
        code = (daily.get("weather_code") or [None] * forecast_days)[index]
        forecast.append({
            "date": date,
            "condition": _WEATHER.get(code, f"Weather code {code}"),
            "high_c": (daily.get("temperature_2m_max") or [None] * forecast_days)[index],
            "low_c": (daily.get("temperature_2m_min") or [None] * forecast_days)[index],
            "rain_chance": (daily.get("precipitation_probability_max") or [None] * forecast_days)[index],
            "wind_kmh": (daily.get("wind_speed_10m_max") or [None] * forecast_days)[index],
        })
    code = current.get("weather_code")
    result = _ok(
        location=", ".join(part for part in (place["name"], place["admin"], place["country"]) if part),
        latitude=place["latitude"], longitude=place["longitude"],
        timezone=payload.get("timezone"), local_time=payload.get("current", {}).get("time"),
        current={
            "temperature_c": current.get("temperature_2m"),
            "feels_like_c": current.get("apparent_temperature"),
            "condition": _WEATHER.get(code, f"Weather code {code}") if code is not None else None,
            "humidity": current.get("relative_humidity_2m"),
            "rain_chance": current.get("precipitation_probability"),
            "wind_kmh": current.get("wind_speed_10m"),
            "observed_at": current.get("time"),
        },
        forecast=forecast,
        units={"temperature": "°C", "wind": "km/h", "rain": "%"},
        fetched_at=now_iso(), note="Forecast data: Open-Meteo.",
    )
    cache.put("weather", key, result)
    return result


# --------------------------------------------------------------------------- stocks
async def resolve_ticker(query: str, *, transport: httpx.AsyncBaseTransport | None = None) -> tuple[str, str]:
    """Resolve a company name or shorthand to ``(symbol, display_name)``."""
    raw = _clean(query, 80)
    raw = re.sub(r"^(?:the\s+)?(?:share|stock)\s+price\s+of\s+", "", raw, flags=re.I)
    raw = re.sub(r"\s+(?:share|stock)\s+price\b.*$", "", raw, flags=re.I).strip(" ?.!")
    if not raw:
        raise RealtimeError("Which company or ticker should I look up?")
    lowered = raw.lower()
    if lowered in _COMPANIES:
        return _COMPANIES[lowered], raw
    compact = lowered.replace(" ltd", "").replace(" limited", "").replace(" inc", "").strip()
    if compact in _COMPANIES:
        return _COMPANIES[compact], raw
    if re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=-]{0,14}", raw) and re.search(r"[A-Z]", raw):
        return raw, raw
    try:
        payload = await request_json("GET", YAHOO_SEARCH_URL,
                                     params={"q": raw, "quotesCount": 8, "newsCount": 0},
                                     headers=_BROWSER_HEADERS, transport=transport)
    except RealtimeError as exc:
        raise RealtimeError(f"I couldn't resolve '{raw}' to a ticker ({exc}). Try the exact symbol.") from exc
    quotes = [q for q in payload.get("quotes") or [] if isinstance(q, dict) and q.get("symbol")]
    if not quotes:
        raise RealtimeError(f"I couldn't find a listed company or ticker called '{raw}'.")
    preferred = next((q for q in quotes if str(q.get("symbol", "")).endswith(".NS")), None)
    choice = preferred or quotes[0]
    return str(choice["symbol"]), _clean(choice.get("longname") or choice.get("shortname") or raw, 120)


def _symbol_meta(symbol: str) -> tuple[str, str]:
    """Best-effort currency and exchange for Finnhub/Alpha Vantage results."""
    upper = symbol.upper()
    if upper.endswith(".NS"):
        return "INR", "NSE"
    if upper.endswith(".BO"):
        return "INR", "BSE"
    if upper.startswith("^"):
        return "USD" if upper not in ("^BSESN", "^NSEI") else "INR", "Index"
    if upper.endswith(("-USD", "-EUR")):
        return "USD", "Crypto"
    return "USD", "US"


def _market_state(meta: dict) -> str:
    """Describe the regular session as pre-open/open/closed from Yahoo metadata."""
    period = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    start, end = period.get("start"), period.get("end")
    now = datetime.now(timezone.utc).timestamp()
    try:
        if start and end:
            return "open" if float(start) <= now <= float(end) else "closed"
    except (TypeError, ValueError):
        pass
    return "unknown"


async def _yahoo_quote(symbol: str, transport) -> dict:
    payload = await request_json("GET", YAHOO_CHART_URL.format(symbol=quote(symbol, safe="")),
                                 params={"range": "1d", "interval": "1d", "includePrePost": "false"},
                                 headers=_BROWSER_HEADERS, transport=transport)
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RealtimeError(str(chart["error"].get("description") or "Yahoo could not find that ticker."))
    rows = chart.get("result") or []
    if not rows:
        raise RealtimeError("Yahoo returned no quote for that ticker.")
    meta = rows[0].get("meta") or {}
    closes = [c for c in (((rows[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or [])
              if c is not None]
    price = _num(meta.get("regularMarketPrice")) or (closes[-1] if closes else None)
    previous = _num(meta.get("chartPreviousClose")) or _num(meta.get("previousClose")) or (closes[0] if closes else None)
    if price is None:
        raise RealtimeError("Yahoo did not return a price for that ticker.")
    change = price - previous if previous is not None else None
    pct = (change / previous * 100) if (change is not None and previous) else _num(meta.get("regularMarketChangePercent"))
    stamp = meta.get("regularMarketTime") or meta.get("regularPriceTime")
    return {
        "symbol": meta.get("symbol") or symbol,
        "name": _clean(meta.get("shortName") or meta.get("longName") or meta.get("symbol") or symbol, 120),
        "price": round(price, 2), "change": round(change, 2) if change is not None else None,
        "change_percent": round(pct, 2) if pct is not None else None,
        "currency": meta.get("currency") or _symbol_meta(symbol)[0],
        "exchange": meta.get("fullExchangeName") or meta.get("exchangeName") or _symbol_meta(symbol)[1],
        "market_state": _market_state(meta), "as_of": _iso(stamp),
        "provider": "Yahoo Finance",
    }


async def _finnhub_quote(symbol: str, api_key: str, transport) -> dict:
    payload = await request_json("GET", FINNHUB_QUOTE_URL,
                                 params={"symbol": symbol, "token": api_key}, transport=transport)
    price, previous = _num(payload.get("c")), _num(payload.get("pc"))
    if price is None or price == 0:
        raise RealtimeError(f"Finnhub has no quote for {symbol}.")
    change, pct = _num(payload.get("d")), _num(payload.get("dp"))
    if change is None and previous is not None:
        change = price - previous
    currency, exchange = _symbol_meta(symbol)
    return {"symbol": symbol, "name": symbol, "price": round(price, 2),
            "change": round(change, 2) if change is not None else None,
            "change_percent": round(pct, 2) if pct is not None else None,
            "currency": currency, "exchange": exchange, "market_state": "unknown",
            "as_of": _iso(payload.get("t")), "provider": "Finnhub"}


async def _alphavantage_quote(symbol: str, api_key: str, transport) -> dict:
    payload = await request_json("GET", ALPHAVANTAGE_URL,
                                 params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key},
                                 transport=transport)
    quote = payload.get("Global Quote") or {}
    price = _num(quote.get("05. price"))
    if price is None:
        note = payload.get("Note") or payload.get("Information") or "Alpha Vantage returned no quote."
        raise RealtimeError(_clean(note, 200))
    currency, exchange = _symbol_meta(symbol)
    pct = _clean(quote.get("10. change percent") or "", 20).rstrip("%")
    return {"symbol": quote.get("01. symbol") or symbol, "name": symbol, "price": round(price, 2),
            "change": _num(quote.get("09. change")), "change_percent": _num(pct),
            "currency": currency, "exchange": exchange, "market_state": "unknown",
            "as_of": _clean(quote.get("07. latest trading day") or "", 40) or None,
            "provider": "Alpha Vantage"}


async def get_stock_quote(symbol_or_company: str, *,
                          transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Price, change, currency, exchange and timestamp for a stock or index."""
    try:
        symbol, name = await resolve_ticker(symbol_or_company, transport=transport)
    except RealtimeError as exc:
        return _fail(str(exc))
    cached = cache.get("quote", symbol.upper())
    if cached is not None:
        return cached
    settings = get_settings()
    attempts = []
    if settings.finnhub_api_key:
        attempts.append(("Finnhub", lambda: _finnhub_quote(symbol, settings.finnhub_api_key, transport)))
    if settings.alphavantage_api_key:
        attempts.append(("Alpha Vantage", lambda: _alphavantage_quote(symbol, settings.alphavantage_api_key, transport)))
    attempts.append(("Yahoo Finance", lambda: _yahoo_quote(symbol, transport)))
    failures: list[str] = []
    for provider, call in attempts:
        try:
            quote = await call()
        except RealtimeError as exc:
            failures.append(f"{provider}: {exc}")
            continue
        quote["name"] = quote.get("name") if quote.get("name") not in (None, "", symbol) else name
        quote.update(ok=True, queried=symbol_or_company, fetched_at=now_iso(),
                     note="Delayed data, not financial advice.")
        cache.put("quote", symbol.upper(), quote)
        return quote
    return _fail("I couldn't fetch that quote. " + " | ".join(failures))


# --------------------------------------------------------------------------- crypto + FX
async def get_crypto_price(coin: str, *, transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """USD/INR price and 24h change from CoinGecko."""
    raw = _clean(coin, 60)
    if not raw:
        return _fail("Which coin should I check?")
    coin_id = _COINS.get(raw.lower().lstrip("$"))
    cached = cache.get("crypto", raw.lower())
    if cached is not None:
        return cached
    try:
        if not coin_id:
            found = await request_json("GET", COINGECKO_SEARCH_URL, params={"query": raw}, transport=transport)
            coins = [c for c in found.get("coins") or [] if isinstance(c, dict) and c.get("id")]
            if not coins:
                return _fail(f"I couldn't find a coin called '{raw}'.")
            coin_id, raw = str(coins[0]["id"]), _clean(coins[0].get("name") or raw, 80)
        payload = await request_json(
            "GET", COINGECKO_SIMPLE_URL,
            params={"ids": coin_id, "vs_currencies": "usd,inr", "include_24hr_change": "true",
                    "include_last_updated_at": "true"}, transport=transport)
    except RealtimeError as exc:
        return _fail(f"Crypto prices are unavailable right now ({exc}).")
    row = payload.get(coin_id) or {}
    if not row:
        return _fail(f"No price was returned for {raw}.")
    result = _ok(coin=_clean(raw, 80), id=coin_id, price_usd=row.get("usd"), price_inr=row.get("inr"),
                 change_24h=round(row["usd_24h_change"], 2) if _num(row.get("usd_24h_change")) is not None else None,
                 as_of=_iso(row.get("last_updated_at")), fetched_at=now_iso(),
                 note="Delayed data, not financial advice.")
    cache.put("crypto", raw.lower(), result)
    return result


async def convert_currency(amount: float, from_currency: str, to_currency: str, *,
                           transport: httpx.AsyncBaseTransport | None = None) -> dict:
    """Convert between currencies with a keyless daily FX feed."""
    base = _clean(from_currency, 8).upper()
    target = _clean(to_currency, 8).upper()
    if not (re.fullmatch(r"[A-Z]{3}", base) and re.fullmatch(r"[A-Z]{3}", target)):
        return _fail("Use three-letter currency codes, for example USD to INR.")
    value = _num(amount)
    if value is None or value < 0:
        return _fail("Give me a positive amount to convert.")
    if base == target:
        return _ok(amount=value, from_currency=base, to_currency=target, rate=1.0, converted=value,
                   as_of=now_iso(), provider="same currency")
    key = f"{base}:{target}"
    cached = cache.get("fx", key)
    if cached is not None:
        result = dict(cached)
        result["amount"], result["converted"] = value, round(value * cached["rate"], 2)
        return result
    try:
        payload = await request_json("GET", FX_URL.format(base=base), transport=transport)
    except RealtimeError as exc:
        return _fail(f"Exchange rates are unavailable right now ({exc}).")
    if payload.get("result") not in (None, "success"):
        return _fail(f"I couldn't convert from {base}.")
    rate = _num((payload.get("rates") or {}).get(target))
    if rate is None:
        return _fail(f"No {base} to {target} rate is available.")
    stamp = payload.get("time_last_update_unix") or payload.get("time_last_update_utc")
    result = _ok(amount=value, from_currency=base, to_currency=target, rate=round(rate, 6),
                 converted=round(value * rate, 2), as_of=_iso(stamp) or _clean(stamp, 40),
                 provider="open.er-api.com", fetched_at=now_iso())
    cache.put("fx", key, {**result, "amount": None, "converted": None})
    return result
