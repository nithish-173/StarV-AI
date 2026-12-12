from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.personal_ai import StarV
from web import api_server
from web_research.realtime_data import RealTimeDataProvider
from web_research.search_provider import DuckDuckGoSearchProvider


class _FakeHttpResponse:
    def __init__(self, payload=None, text: str = "", status_code: int = 200) -> None:
        self._payload = payload
        self.text = text
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "https://example.com"),
                response=httpx.Response(self.status_code),
            )

    def json(self):
        return self._payload


class _FakeOnlineClient:
    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def get(self, url: str, params=None) -> _FakeHttpResponse:
        if "geocoding-api.open-meteo.com" in url:
            return _FakeHttpResponse(
                {
                    "results": [
                        {
                            "name": "Chennai",
                            "admin1": "Tamil Nadu",
                            "country": "India",
                            "latitude": 13.0878,
                            "longitude": 80.2785,
                        }
                    ]
                }
            )
        if "api.open-meteo.com" in url:
            return _FakeHttpResponse(
                {
                    "timezone": "Asia/Kolkata",
                    "current": {
                        "time": "2026-12-11T23:00",
                        "temperature_2m": 27.4,
                        "apparent_temperature": 29.1,
                        "relative_humidity_2m": 78,
                        "wind_speed_10m": 12.5,
                        "weather_code": 2,
                    },
                }
            )
        if "open.er-api.com" in url:
            return _FakeHttpResponse(
                {
                    "result": "success",
                    "time_last_update_utc": "Fri, 11 Dec 2026 00:00:01 +0000",
                    "rates": {"INR": 84.52, "EUR": 0.92},
                }
            )
        if "api.coingecko.com" in url:
            return _FakeHttpResponse(
                {
                    "bitcoin": {
                        "usd": 98500.25,
                        "inr": 8325000.0,
                        "usd_24h_change": 2.35,
                    }
                }
            )
        if "news.google.com/rss/search" in url:
            rss_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<rss><channel>"
                "<item><title>AI Research Milestone Released</title>"
                "<link>https://news.example.org/ai-1</link>"
                "<pubDate>Fri, 11 Dec 2026 12:00:00 GMT</pubDate></item>"
                "</channel></rss>"
            )
            return _FakeHttpResponse(text=rss_xml)
        return _FakeHttpResponse({}, status_code=404)


def test_realtime_classifier_preserves_conversation_phrases() -> None:
    assert RealTimeDataProvider.classify_realtime_category("How is today") is None
    assert RealTimeDataProvider.classify_realtime_category("what time is it right now") == "datetime"
    assert RealTimeDataProvider.classify_realtime_category("weather in Chennai") == "weather"
    assert RealTimeDataProvider.classify_realtime_category("convert 10 usd to inr") == "currency"
    assert RealTimeDataProvider.classify_realtime_category("bitcoin price today") == "crypto"
    assert RealTimeDataProvider.classify_realtime_category("latest news in AI") == "news_or_current"
    assert RealTimeDataProvider.classify_realtime_category("Latest AI news") == "news_or_current"


def test_realtime_providers_return_structured_live_answers() -> None:
    provider = RealTimeDataProvider(client_factory=lambda timeout=8.0: _FakeOnlineClient())

    dt_res = provider.fetch("What is today's date?")
    assert dt_res is not None
    assert "UTC time:" in dt_res.summary

    wx_res = provider.fetch("Current weather in Chennai")
    assert wx_res is not None
    assert "Chennai" in wx_res.summary
    assert "27.4°C" in wx_res.summary

    fx_res = provider.fetch("Convert 10 USD to INR")
    assert fx_res is not None
    assert "845.2000 INR" in fx_res.summary

    btc_res = provider.fetch("What is bitcoin price today?")
    assert btc_res is not None
    assert "98,500.25" in btc_res.summary

    news_res = provider.fetch("Latest news in AI")
    assert news_res is not None
    assert "AI Research Milestone Released" in news_res.summary

    status = provider.connectivity_status(web_research_allowed=True, force_refresh=True)
    assert status["online_reachable"] is True


def test_starv_realtime_routing_and_permission_enforcement() -> None:
    starv = StarV()
    starv.realtime_data = RealTimeDataProvider(client_factory=lambda timeout=8.0: _FakeOnlineClient())

    orig_allowed = starv.permissions.is_allowed("Web Research")
    try:
        starv.permissions.deny("Web Research")
        blocked = starv.answer("Current weather in Chennai")
        assert "Web Research" in blocked

        # Local clock still works offline.
        clock_reply = starv.answer("What time is it right now?")
        assert "UTC time:" in clock_reply

        starv.permissions.allow("Web Research")
        wx_reply = starv.answer("Current weather in Chennai")
        assert "27.4°C" in wx_reply
        assert "```" not in wx_reply
    finally:
        if orig_allowed:
            starv.permissions.allow("Web Research")
        else:
            starv.permissions.deny("Web Research")


def test_duckduckgo_html_error_falls_back_to_wiki_api(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ClientMock:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def post(self, url, data=None):
            raise httpx.ConnectError("html blocked")

        def get(self, url, params=None):
            if "api.duckduckgo.com" in url:
                return _FakeHttpResponse(
                    {
                        "Heading": "Python",
                        "AbstractURL": "https://en.wikipedia.org/wiki/Python",
                        "AbstractText": "Python is a high-level programming language.",
                    }
                )
            return _FakeHttpResponse({"query": {"search": []}})

    monkeypatch.setattr("web_research.search_provider.httpx.Client", _ClientMock)
    results = DuckDuckGoSearchProvider().search("Python programming")
    assert len(results) >= 1
    assert results[0].url == "https://en.wikipedia.org/wiki/Python"


def test_realtime_api_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        api_server.personal_ai,
        "realtime_data",
        RealTimeDataProvider(client_factory=lambda timeout=8.0: _FakeOnlineClient()),
    )
    client = TestClient(api_server.app)

    res = client.get("/api/realtime/status?refresh=true")
    assert res.status_code == 200
    body = res.json()
    assert "web_research_enabled" in body
    assert "providers" in body

    unauth = client.post("/api/realtime/permission", json={"enabled": True})
    assert unauth.status_code == 401

    monkeypatch.setattr(api_server, "authenticated_user_id", lambda request: 1)
    orig_allowed = api_server.personal_ai.permissions.is_allowed("Web Research")
    try:
        disabled = client.post("/api/realtime/permission", json={"enabled": False})
        assert disabled.status_code == 200
        assert disabled.json()["web_research_enabled"] is False

        enabled = client.post("/api/realtime/permission", json={"enabled": True})
        assert enabled.status_code == 200
        assert enabled.json()["web_research_enabled"] is True
        assert enabled.json()["online_reachable"] is True
    finally:
        if orig_allowed:
            api_server.personal_ai.permissions.allow("Web Research")
        else:
            api_server.personal_ai.permissions.deny("Web Research")
