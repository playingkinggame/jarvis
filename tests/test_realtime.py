"""Realtime tools: search fallback, ticker resolution, SSRF blocking and parsers."""
from __future__ import annotations

import httpx
import pytest

from backend.realtime import cache, tools


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    from backend.config import get_settings

    for name in ("TAVILY_API_KEY", "SERPAPI_API_KEY", "FINNHUB_API_KEY", "ALPHAVANTAGE_API_KEY"):
        monkeypatch.setenv(name, "")
    get_settings.cache_clear()
    cache.clear()
    yield
    get_settings.cache_clear()
    cache.clear()


@pytest.fixture()
def keys(monkeypatch):
    from backend.config import get_settings

    def apply(*, tavily: str = "", serpapi: str = "") -> None:
        monkeypatch.setenv("TAVILY_API_KEY", tavily)
        monkeypatch.setenv("SERPAPI_API_KEY", serpapi)
        get_settings.cache_clear()

    return apply


@pytest.mark.asyncio
async def test_search_falls_back_from_tavily_to_serpapi(keys):
    keys(tavily="tav-key", serpapi="serp-key")
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if "tavily.com" in str(request.url):
            return httpx.Response(429, text="quota exceeded")
        return httpx.Response(200, json={"organic_results": [{
            "title": "ISRO sets a launch date", "link": "https://www.isro.gov.in/update",
            "snippet": "The next mission is scheduled.", "date": "2026-11-28"}]})

    result = await tools.web_search("ISRO latest launch", transport=httpx.MockTransport(handler))
    assert result["ok"] is True
    assert result["provider"] == "serpapi"
    assert result["results"][0]["url"] == "https://www.isro.gov.in/update"
    assert any("tavily.com" in url for url in seen) and any("serpapi.com" in url for url in seen)


@pytest.mark.asyncio
async def test_search_without_keys_explains_what_to_configure(keys):
    keys()
    result = await tools.web_search("anything current")
    assert result["ok"] is False
    assert "TAVILY_API_KEY" in result["error"] and "SERPAPI_API_KEY" in result["error"]


@pytest.mark.asyncio
async def test_ticker_resolution_uses_aliases_and_search():
    assert await tools.resolve_ticker("Reliance") == ("RELIANCE.NS", "Reliance")
    assert (await tools.resolve_ticker("TCS"))[0] == "TCS.NS"
    assert (await tools.resolve_ticker("Apple"))[0] == "AAPL"
    assert (await tools.resolve_ticker("NVDA"))[0] == "NVDA"

    def handler(request: httpx.Request) -> httpx.Response:
        assert "finance.yahoo.com" in str(request.url)
        return httpx.Response(200, json={"quotes": [
            {"symbol": "ZZZ.BO", "shortname": "Zeta Ltd", "quoteType": "EQUITY"},
            {"symbol": "ZZZ.NS", "shortname": "Zeta Ltd", "quoteType": "EQUITY"}]})

    symbol, name = await tools.resolve_ticker("Zeta Ltd", transport=httpx.MockTransport(handler))
    assert symbol == "ZZZ.NS" and name == "Zeta Ltd"


@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "http://127.0.0.1/secret", "http://localhost:8000/", "http://169.254.169.254/latest/meta-data",
    "http://10.0.0.5/admin", "http://[::1]/", "file:///etc/passwd", "ftp://example.com/file",
    "http://user:pass@example.com/",
])
async def test_ssrf_guard_blocks_private_and_non_http_urls(url):
    with pytest.raises(tools.RealtimeError):
        await tools.validate_public_url(url)


@pytest.mark.asyncio
async def test_ssrf_guard_allows_public_literal_ips():
    assert await tools.validate_public_url("https://8.8.8.8/page") == "https://8.8.8.8/page"


@pytest.mark.asyncio
async def test_fetch_page_rejects_loopback_without_making_a_request():
    result = await tools.fetch_page("http://127.0.0.1:8000/admin")
    assert result["ok"] is False and "private" in result["error"].lower()


@pytest.mark.asyncio
async def test_fetch_page_extracts_readable_text():
    def handler(request: httpx.Request) -> httpx.Response:
        html = ("<html><head><title>ISRO update</title><style>.x{}</style></head><body>"
                "<nav>Home</nav><article><h1>Launch</h1><p>The mission is scheduled.</p>"
                "<script>alert('x')</script></article><footer>Copyright</footer></body></html>")
        return httpx.Response(200, text=html, headers={"content-type": "text/html; charset=utf-8"})

    result = await tools.fetch_page("https://8.8.8.8/news", transport=httpx.MockTransport(handler))
    assert result["ok"] is True
    assert result["title"] == "ISRO update"
    assert "The mission is scheduled." in result["text"]
    assert "Copyright" not in result["text"] and "alert" not in result["text"]


@pytest.mark.asyncio
async def test_weather_parses_current_conditions_and_forecast():
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in str(request.url):
            return httpx.Response(200, json={"results": [{
                "name": "Chennai", "admin1": "Tamil Nadu", "country": "India",
                "latitude": 13.08, "longitude": 80.27, "timezone": "Asia/Kolkata"}]})
        return httpx.Response(200, json={
            "timezone": "Asia/Kolkata",
            "current": {"time": "2026-11-29T11:30", "temperature_2m": 31.4, "apparent_temperature": 35.0,
                        "relative_humidity_2m": 68, "precipitation_probability": 20,
                        "weather_code": 61, "wind_speed_10m": 12.5},
            "daily": {"time": ["2026-11-29"], "weather_code": [61], "temperature_2m_max": [32],
                      "temperature_2m_min": [24], "precipitation_probability_max": [70],
                      "wind_speed_10m_max": [18]}})

    result = await tools.get_weather("Chennai", 1, transport=httpx.MockTransport(handler))
    assert result["ok"] is True
    assert result["location"].startswith("Chennai")
    assert result["current"]["temperature_c"] == 31.4
    assert result["current"]["condition"] == "Light rain"
    assert result["forecast"][0]["rain_chance"] == 70
