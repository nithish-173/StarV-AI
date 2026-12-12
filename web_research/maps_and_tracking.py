"""Google Maps connector (API key or OSM Nominatim/OSRM fallback) + Live Real-Time Tracker."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

import httpx


@dataclass(frozen=True)
class MapResult:
    """Structured geocoding, place, or route result."""

    query: str
    mode: str
    summary: str
    google_maps_url: str
    coordinates: dict[str, float] | None = None
    distance_km: float | None = None
    duration_min: float | None = None
    provider: str = ""
    raw_data: dict[str, Any] = field(default_factory=dict)


class GoogleMapsConnector:
    """Geocode places, search locations, and compute routes with Google Maps API + OSM fallback."""

    _HEADERS = {
        "User-Agent": "StarVMapsClient/1.0 (+https://github.com/starv; geocoding)"
    }

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 10.0,
        client_factory: Any = None,
    ) -> None:
        self.api_key = str(
            api_key if api_key is not None else os.environ.get("GOOGLE_MAPS_API_KEY", "")
        ).strip()
        self.timeout = float(timeout)
        self._client_factory = client_factory

    def _http_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(timeout=self.timeout)
        return httpx.Client(timeout=self.timeout, follow_redirects=True, headers=self._HEADERS)

    def status(self) -> dict[str, Any]:
        return {
            "google_maps_api_key_set": bool(self.api_key),
            "fallback_provider": "OpenStreetMap Nominatim + OSRM",
            "ready": True,
        }

    @staticmethod
    def build_share_url(query: str, origin: str | None = None, destination: str | None = None) -> str:
        if origin and destination:
            return (
                "https://www.google.com/maps/dir/?api=1"
                f"&origin={quote_plus(origin.strip())}"
                f"&destination={quote_plus(destination.strip())}"
            )
        return f"https://www.google.com/maps/search/?api=1&query={quote_plus(query.strip())}"

    @staticmethod
    def parse_route_query(question: str) -> tuple[str, str] | None:
        m = re.search(
            r"\b(?:directions?|route|distance|travel time|how far)\b.*?\bfrom\s+(.+?)\s+to\s+(.+?)[?!.]*$",
            str(question or "").strip(),
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).strip(" ,."), m.group(2).strip(" ,.")
        m2 = re.search(
            r"\bdistance between\s+(.+?)\s+and\s+(.+?)[?!.]*$",
            str(question or "").strip(),
            flags=re.IGNORECASE,
        )
        if m2:
            return m2.group(1).strip(" ,."), m2.group(2).strip(" ,.")
        return None

    def geocode(self, place: str) -> dict[str, Any] | None:
        place = str(place or "").strip()
        if not place:
            return None
        with self._http_client() as client:
            if self.api_key:
                resp = client.get(
                    "https://maps.googleapis.com/maps/api/geocode/json",
                    params={"address": place, "key": self.api_key},
                )
                resp.raise_for_status()
                payload = resp.json()
                results = payload.get("results") or []
                if results:
                    top = results[0]
                    loc = top["geometry"]["location"]
                    return {
                        "name": top.get("formatted_address", place),
                        "lat": float(loc["lat"]),
                        "lon": float(loc["lng"]),
                        "provider": "Google Maps Geocoding API",
                    }
            resp = client.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": place, "format": "jsonv2", "limit": 1},
            )
            resp.raise_for_status()
            rows = resp.json()
            if isinstance(rows, list) and rows:
                top = rows[0]
                return {
                    "name": str(top.get("display_name") or place),
                    "lat": float(top["lat"]),
                    "lon": float(top["lon"]),
                    "provider": "OpenStreetMap Nominatim",
                }
        return None

    def directions(self, origin: str, destination: str) -> MapResult | None:
        share_url = self.build_share_url("", origin=origin, destination=destination)
        with self._http_client() as client:
            if self.api_key:
                resp = client.get(
                    "https://maps.googleapis.com/maps/api/directions/json",
                    params={"origin": origin, "destination": destination, "key": self.api_key},
                )
                resp.raise_for_status()
                data = resp.json()
                routes = data.get("routes") or []
                if routes and routes[0].get("legs"):
                    leg = routes[0]["legs"][0]
                    dist_km = round(float(leg["distance"]["value"]) / 1000.0, 2)
                    dur_min = round(float(leg["duration"]["value"]) / 60.0, 1)
                    summary = (
                        f"Route from {leg.get('start_address', origin)} to "
                        f"{leg.get('end_address', destination)}: {dist_km} km "
                        f"(estimated drive {dur_min} min).\nGoogle Maps: {share_url}"
                    )
                    return MapResult(
                        query=f"{origin} -> {destination}",
                        mode="directions",
                        summary=summary,
                        google_maps_url=share_url,
                        distance_km=dist_km,
                        duration_min=dur_min,
                        provider="Google Maps Directions API",
                        raw_data=leg,
                    )

        start = self.geocode(origin)
        end = self.geocode(destination)
        if not start or not end:
            return None

        with self._http_client() as client:
            osrm_url = (
                f"https://router.project-osrm.org/route/v1/driving/"
                f"{start['lon']},{start['lat']};{end['lon']},{end['lat']}"
            )
            resp = client.get(osrm_url, params={"overview": "false"})
            resp.raise_for_status()
            data = resp.json()
            routes = data.get("routes") or []
            if not routes:
                return None
            route = routes[0]
            dist_km = round(float(route["distance"]) / 1000.0, 2)
            dur_min = round(float(route["duration"]) / 60.0, 1)
            summary = (
                f"Route from {start['name']} to {end['name']}: {dist_km} km "
                f"(estimated drive {dur_min} min).\nGoogle Maps: {share_url}"
            )
            return MapResult(
                query=f"{origin} -> {destination}",
                mode="directions",
                summary=summary,
                google_maps_url=share_url,
                distance_km=dist_km,
                duration_min=dur_min,
                provider=f"{start['provider']} + OSRM",
                raw_data=route,
            )

    def query(
        self,
        question: str,
        *,
        origin: str | None = None,
        destination: str | None = None,
    ) -> MapResult | None:
        if origin and destination:
            return self.directions(origin, destination)
        route_pair = self.parse_route_query(question)
        if route_pair:
            return self.directions(route_pair[0], route_pair[1])

        place = re.sub(
            r"\b(?:google maps?|map of|location of|coordinates of|where is|find location|locate)\b",
            " ",
            str(question or ""),
            flags=re.IGNORECASE,
        )
        place = " ".join(place.split()).strip(" ?.!," )
        if not place:
            return None
        geo = self.geocode(place)
        if not geo:
            return None
        share_url = self.build_share_url(place)
        summary = (
            f"Location: {geo['name']} (Lat {geo['lat']:.4f}, Lon {geo['lon']:.4f}).\n"
            f"Google Maps: {share_url}"
        )
        return MapResult(
            query=place,
            mode="place",
            summary=summary,
            google_maps_url=share_url,
            coordinates={"lat": geo["lat"], "lon": geo["lon"]},
            provider=str(geo["provider"]),
            raw_data=geo,
        )


class LiveDataTracker:
    """Maintains an in-memory bounded history of live real-time snapshots and optional Supabase sync."""

    def __init__(
        self,
        *,
        realtime_provider: Any = None,
        maps_connector: GoogleMapsConnector | None = None,
        supabase_connector: Any = None,
        max_snapshots: int = 50,
    ) -> None:
        self.realtime_provider = realtime_provider
        self.maps_connector = maps_connector or GoogleMapsConnector()
        self.supabase_connector = supabase_connector
        self.max_snapshots = max(5, int(max_snapshots))
        self.history: list[dict[str, Any]] = []

    def track_once(
        self,
        queries: list[str] | None = None,
        *,
        sync_supabase: bool = False,
        supabase_table: str = "starv_live_telemetry",
    ) -> dict[str, Any]:
        samples: list[dict[str, Any]] = []
        now_utc = datetime.now(timezone.utc).isoformat()
        for q in queries or ["What is today's date?"]:
            entry: dict[str, Any] = {"query": q, "timestamp": now_utc}
            if self.realtime_provider is not None:
                res = self.realtime_provider.fetch(q)
                if res is not None:
                    entry["category"] = res.category
                    entry["summary"] = res.summary
                    entry["sources"] = list(res.sources)
            samples.append(entry)

        snapshot = {"recorded_at": now_utc, "items": samples}
        self.history.append(snapshot)
        if len(self.history) > self.max_snapshots:
            self.history = self.history[-self.max_snapshots :]

        if (
            sync_supabase
            and self.supabase_connector is not None
            and getattr(self.supabase_connector, "config", None) is not None
            and self.supabase_connector.config.is_configured
        ):
            self.supabase_connector.upsert(
                supabase_table,
                {"recorded_at": now_utc, "items": samples},
            )
        return snapshot
