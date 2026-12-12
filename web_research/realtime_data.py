"""Live real-time online data providers (Clock, Weather, FX, Crypto, Public News RSS)."""

from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import httpx


WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_CURRENCY_ALIASES: dict[str, str] = {
    "dollar": "USD",
    "dollars": "USD",
    "us dollar": "USD",
    "usd": "USD",
    "rupee": "INR",
    "rupees": "INR",
    "indian rupee": "INR",
    "inr": "INR",
    "euro": "EUR",
    "euros": "EUR",
    "eur": "EUR",
    "pound": "GBP",
    "pounds": "GBP",
    "gbp": "GBP",
    "yen": "JPY",
    "jpy": "JPY",
    "aud": "AUD",
    "cad": "CAD",
    "sgd": "SGD",
    "aed": "AED",
    "sar": "SAR",
}

_CRYPTO_IDS: dict[str, tuple[str, str]] = {
    "bitcoin": ("bitcoin", "Bitcoin (BTC)"),
    "btc": ("bitcoin", "Bitcoin (BTC)"),
    "ethereum": ("ethereum", "Ethereum (ETH)"),
    "eth": ("ethereum", "Ethereum (ETH)"),
    "solana": ("solana", "Solana (SOL)"),
    "sol": ("solana", "Solana (SOL)"),
    "dogecoin": ("dogecoin", "Dogecoin (DOGE)"),
    "doge": ("dogecoin", "Dogecoin (DOGE)"),
    "ripple": ("ripple", "XRP"),
    "xrp": ("ripple", "XRP"),
}


@dataclass(frozen=True)
class RealTimeResult:
    """Structured live data payload fetched for a real-time user query."""

    category: str
    summary: str
    sources: list[str] = field(default_factory=list)
    collected_at: str = ""
    raw_data: dict[str, Any] = field(default_factory=dict)
    requires_network: bool = True


class RealTimeDataProvider:
    """Fetches structured real-time information from documented public endpoints."""

    _HEADERS = {
        "User-Agent": "StarVRealTimeClient/1.0 (+https://github.com/starv; live-query)"
    }

    def __init__(
        self,
        timeout: float = 8.0,
        probe_timeout: float = 2.0,
        client_factory: Any = None,
    ) -> None:
        self.timeout = float(timeout)
        self.probe_timeout = float(probe_timeout)
        self._client_factory = client_factory
        self._last_probe_at: float = 0.0
        self._last_status: dict[str, Any] | None = None

    def _http_client(self, timeout: float | None = None) -> Any:
        effective = self.timeout if timeout is None else float(timeout)
        if self._client_factory is not None:
            return self._client_factory(timeout=effective)
        return httpx.Client(timeout=effective, follow_redirects=True, headers=self._HEADERS)

    @classmethod
    def classify_realtime_category(cls, question: str) -> str | None:
        """Identify whether a query asks for live real-time data and return its category."""
        q = " ".join(str(question or "").strip().split())
        low = q.lower()
        if not low:
            return None

        # Explicit clock / date queries
        if re.search(
            r"\b(?:what time is it|current time|time right now|time now|"
            r"today(?:'s|s)? date|what is today(?:'s|s)? date|current date|what day is today|what year is it)\b",
            low,
        ):
            return "datetime"

        # Weather & live temperature queries
        if re.search(
            r"\b(?:weather|forecast|temperature|humidity|rain(?:ing)?)\b",
            low,
        ) and (
            re.search(r"\b(?:in|at|for|today|now|current|live|outside)\b", low)
            or low.startswith(("weather ", "forecast ", "temperature "))
        ):
            return "weather"

        # Currency exchange conversion / FX rate
        if re.search(
            r"\b(?:exchange rate|currency rate|fx rate|convert)\b",
            low,
        ) or re.search(
            r"\b(?:" + "|".join(_CURRENCY_ALIASES.keys()) + r")\s+(?:to|in|vs)\s+(?:"
            + "|".join(_CURRENCY_ALIASES.keys()) + r")\b",
            low,
        ):
            return "currency"

        # Crypto live price
        if re.search(r"\b(?:" + "|".join(_CRYPTO_IDS.keys()) + r")\b", low) and re.search(
            r"\b(?:price|rate|value|worth|today|now|live|current)\b",
            low,
        ):
            return "crypto"

        # Live map / route / location queries
        if re.search(
            r"\b(?:google maps?|map of|coordinates of|directions?\s+(?:from|to)|distance\s+(?:from|between))\b",
            low,
        ):
            return "maps"

        # Breaking news, live updates, current officeholders, recent scores/releases
        if re.search(
            r"\b(?:latest|breaking|recent|today(?:'s|s)?|current)\b.*\b(?:news|headlines|updates?)\b|"
            r"\b(?:news|headlines)\s+(?:about|on|for|in|today)\b|"
            r"\b(?:latest version|current (?:pm|prime minister|president|ceo|chief minister|score)|"
            r"live score|stock price)\b",
            low,
        ):
            return "news_or_current"

        return None

    @staticmethod
    def fetch_datetime(question: str = "") -> RealTimeResult:
        """Return exact current local and UTC date/time."""
        now_local = datetime.now().astimezone()
        now_utc = now_local.astimezone(timezone.utc)
        tz_name = now_local.tzname() or "Local"
        summary = (
            f"Current local date and time ({tz_name}): "
            f"{now_local.strftime('%A, %B %d, %Y at %I:%M:%S %p %Z')}. "
            f"UTC time: {now_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}."
        )
        return RealTimeResult(
            category="datetime",
            summary=summary,
            sources=["System Real-Time Clock"],
            collected_at=now_utc.isoformat(),
            raw_data={
                "local_iso": now_local.isoformat(),
                "utc_iso": now_utc.isoformat(),
            },
            requires_network=False,
        )

    @staticmethod
    def _extract_location(question: str) -> str:
        low = str(question or "").strip()
        m = re.search(
            r"\b(?:in|for|at|around)\s+([A-Za-z][A-Za-z\s,.-]{1,50}?)(?:\s+(?:today|now|currently|right now))?[?!.]*$",
            low,
            flags=re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip(" ,.?!")
            if candidate and candidate.lower() not in {"the", "a", "my", "this"}:
                return candidate
        cleaned = re.sub(
            r"\b(?:what|is|the|current|live|today(?:'s)?|weather|forecast|temperature|like)\b",
            " ",
            low,
            flags=re.IGNORECASE,
        )
        cleaned = " ".join(cleaned.split()).strip(" ,.?!")
        return cleaned

    def fetch_weather(self, question: str) -> RealTimeResult | None:
        """Fetch live current weather via Open-Meteo Geocoding + Forecast APIs."""
        location = self._extract_location(question)
        if not location:
            return None
        with self._http_client() as client:
            geo_resp = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1, "language": "en", "format": "json"},
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()
            results = geo_data.get("results") or []
            if not results:
                return None
            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            display_name = ", ".join(
                str(p) for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
            )

            wx_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "timezone": "auto",
                },
            )
            wx_resp.raise_for_status()
            wx_data = wx_resp.json()
            current = wx_data.get("current") or {}
            temp = current.get("temperature_2m")
            feels = current.get("apparent_temperature")
            humidity = current.get("relative_humidity_2m")
            wind = current.get("wind_speed_10m")
            code = int(current.get("weather_code", -1)) if current.get("weather_code") is not None else -1
            condition = WMO_WEATHER_CODES.get(code, "Observed weather")
            obs_time = str(current.get("time") or wx_data.get("timezone") or "")

            summary = (
                f"Live weather for {display_name}: {condition}, temperature {temp}°C "
                f"(feels like {feels}°C), humidity {humidity}%, wind speed {wind} km/h"
                + (f" (observed at {obs_time})." if obs_time else ".")
            )
            return RealTimeResult(
                category="weather",
                summary=summary,
                sources=[f"https://open-meteo.com/ (Lat {lat}, Lon {lon})"],
                collected_at=datetime.now(timezone.utc).isoformat(),
                raw_data={"location": display_name, "current": current},
                requires_network=True,
            )

    @staticmethod
    def _parse_currency_pair(question: str) -> tuple[float, str, str] | None:
        low = str(question or "").lower()
        amt_match = re.search(r"\b(\d+(?:\.\d+)?)\b", low)
        amount = float(amt_match.group(1)) if amt_match else 1.0

        tokens = "|".join(sorted(_CURRENCY_ALIASES.keys(), key=len, reverse=True))
        m = re.search(
            rf"\b({tokens})\s+(?:to|in|into|vs|against)\s+({tokens})\b",
            low,
        )
        if m:
            src = _CURRENCY_ALIASES[m.group(1)]
            dst = _CURRENCY_ALIASES[m.group(2)]
            return amount, src, dst
        return None

    def fetch_currency(self, question: str) -> RealTimeResult | None:
        """Fetch live foreign exchange rate via Open ExchangeRate API."""
        parsed = self._parse_currency_pair(question)
        if not parsed:
            return None
        amount, base, target = parsed
        with self._http_client() as client:
            resp = client.get(f"https://open.er-api.com/v6/latest/{base}")
            resp.raise_for_status()
            data = resp.json()
            if data.get("result") != "success":
                return None
            rates = data.get("rates") or {}
            if target not in rates:
                return None
            rate = float(rates[target])
            converted = amount * rate
            updated = str(data.get("time_last_update_utc") or "")
            summary = (
                f"Live exchange rate: {amount:g} {base} = {converted:.4f} {target} "
                f"(1 {base} = {rate:.4f} {target})"
                + (f", updated {updated}." if updated else ".")
            )
            return RealTimeResult(
                category="currency",
                summary=summary,
                sources=[f"https://open.er-api.com/v6/latest/{base}"],
                collected_at=datetime.now(timezone.utc).isoformat(),
                raw_data={"base": base, "target": target, "amount": amount, "rate": rate},
                requires_network=True,
            )

    def fetch_crypto(self, question: str) -> RealTimeResult | None:
        """Fetch live cryptocurrency price via CoinGecko public API."""
        low = str(question or "").lower()
        matched_id = None
        matched_label = ""
        for alias, (cg_id, label) in _CRYPTO_IDS.items():
            if re.search(rf"\b{re.escape(alias)}\b", low):
                matched_id = cg_id
                matched_label = label
                break
        if not matched_id:
            return None
        with self._http_client() as client:
            resp = client.get(
                "https://api.coingecko.com/api/v3/simple/price",
                params={
                    "ids": matched_id,
                    "vs_currencies": "usd,inr",
                    "include_24hr_change": "true",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            coin = data.get(matched_id) or {}
            usd = coin.get("usd")
            inr = coin.get("inr")
            chg = coin.get("usd_24h_change")
            if usd is None:
                return None
            chg_txt = f" ({float(chg):+.2f}% 24h)" if chg is not None else ""
            inr_txt = f" / ₹{inr:,.2f} INR" if inr is not None else ""
            summary = f"Live price of {matched_label}: ${usd:,.2f} USD{inr_txt}{chg_txt}."
            return RealTimeResult(
                category="crypto",
                summary=summary,
                sources=[f"https://api.coingecko.com/api/v3/simple/price?ids={matched_id}&vs_currencies=usd,inr"],
                collected_at=datetime.now(timezone.utc).isoformat(),
                raw_data={"coin": matched_id, "prices": coin},
                requires_network=True,
            )

    def fetch_news(self, question: str, max_items: int = 4) -> RealTimeResult | None:
        """Fetch recent headlines from Google News RSS XML feed."""
        cleaned = re.sub(
            r"\b(?:tell me|show me|give me|what is|what are|the|latest news on|latest news|breaking news|today(?:'s)? news)\b",
            " ",
            str(question or ""),
            flags=re.IGNORECASE,
        )
        topic = " ".join(cleaned.split()).strip(" ?.!," ) or "world technology"
        url = f"https://news.google.com/rss/search?q={quote_plus(topic)}&hl=en-IN&gl=IN&ceid=IN:en"
        with self._http_client() as client:
            resp = client.get(url)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)

        items = root.findall(".//item")[:max_items]
        if not items:
            return None

        lines: list[str] = []
        sources: list[str] = []
        for idx, item in enumerate(items, 1):
            title = str(item.findtext("title") or "").strip()
            pub_date = str(item.findtext("pubDate") or "").strip()
            link = str(item.findtext("link") or "").strip()
            if title:
                date_part = f" ({pub_date})" if pub_date else ""
                lines.append(f"{idx}. {title}{date_part}")
            if link:
                sources.append(link)
        if not lines:
            return None

        summary = f"Latest online news for '{topic}':\n" + "\n".join(lines)
        return RealTimeResult(
            category="news_or_current",
            summary=summary,
            sources=sources[:max_items],
            collected_at=datetime.now(timezone.utc).isoformat(),
            raw_data={"topic": topic, "headline_count": len(lines)},
            requires_network=True,
        )

    def fetch(self, question: str) -> RealTimeResult | None:
        """Dispatch real-time query to its live public provider."""
        category = self.classify_realtime_category(question)
        if category is None:
            return None
        if category == "datetime":
            return self.fetch_datetime(question)
        if category == "weather":
            return self.fetch_weather(question)
        if category == "currency":
            return self.fetch_currency(question)
        if category == "crypto":
            return self.fetch_crypto(question)
        if category == "news_or_current":
            return self.fetch_news(question)
        if category == "maps":
            from web_research.maps_and_tracking import GoogleMapsConnector

            m_res = GoogleMapsConnector(timeout=self.timeout, client_factory=self._client_factory).query(question)
            if m_res is None:
                return None
            return RealTimeResult(
                category="maps",
                summary=m_res.summary,
                sources=[m_res.google_maps_url],
                collected_at=datetime.now(timezone.utc).isoformat(),
                raw_data=m_res.raw_data,
                requires_network=True,
            )
        return None

    def connectivity_status(
        self,
        *,
        web_research_allowed: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Probe online reachability for StarV status & UI feed cleanly."""
        now_mono = time.monotonic()
        if (
            not force_refresh
            and self._last_status is not None
            and (now_mono - self._last_probe_at) < 15.0
            and self._last_status.get("web_research_enabled") == web_research_allowed
        ):
            return dict(self._last_status)

        now_utc = datetime.now(timezone.utc).isoformat()
        if not web_research_allowed:
            status = {
                "web_research_enabled": False,
                "online_reachable": False,
                "checked_at": now_utc,
                "providers": ["Local Clock"],
                "error": "Web Research permission is disabled.",
            }
            self._last_probe_at = now_mono
            self._last_status = status
            return dict(status)

        in_pytest = "PYTEST_CURRENT_TEST" in os.environ
        online_ok = False
        err: str | None = None
        if in_pytest and self._client_factory is None:
            online_ok = False
            err = "Network probe skipped during unit test isolation."
        else:
            try:
                with self._http_client(timeout=self.probe_timeout) as client:
                    resp = client.get("https://api.open-meteo.com/v1/forecast?latitude=13.08&longitude=80.27&current=temperature_2m")
                    online_ok = resp.status_code == 200
                    if not online_ok:
                        err = f"HTTP {resp.status_code}"
            except Exception as exc:
                online_ok = False
                err = f"{type(exc).__name__}: {exc}"

        status = {
            "web_research_enabled": True,
            "online_reachable": online_ok,
            "checked_at": now_utc,
            "providers": [
                "Live Clock & Date",
                "Open-Meteo Weather API",
                "Open Exchange FX API",
                "CoinGecko Crypto API",
                "Google News RSS & Wikipedia/DDG Search",
            ],
            "error": err,
        }
        self._last_probe_at = now_mono
        self._last_status = status
        return dict(status)
