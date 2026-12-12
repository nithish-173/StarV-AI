from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.research_and_multimodal_agent import (
    AstraMultimodalAgent,
    ClaudeStyleResearchAgent,
    HallucinationGuardPipeline,
)
from integrations.supabase_langchain import (
    StarVResearchChain,
    StarVRunnable,
    SupabaseConfig,
    SupabaseConnector,
)
from permissions.permission_manager import PermissionManager
from tools.vision_desktop_browser import (
    BrowserController,
    CapturedFrame,
    DesktopController,
    ScreenObserver,
    VisionAnalyzer,
)
from web import api_server
from web_research.maps_and_tracking import GoogleMapsConnector, LiveDataTracker
from web_research.realtime_data import RealTimeDataProvider


class _FakeResponse:
    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        assert self.status_code < 400

    def json(self):
        return self._payload


class _FakeSupabaseClient:
    def __init__(self, store: list[dict]) -> None:
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def get(self, url, params=None, headers=None):
        return _FakeResponse(self._store)

    def post(self, url, params=None, json=None, headers=None):
        if "/rpc/" in url:
            return _FakeResponse({"ok": True, "params": json})
        if isinstance(json, list):
            self._store.extend(json)
        return _FakeResponse(json)


class _FakeMapsHttpClient:
    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def get(self, url, params=None):
        if "nominatim.openstreetmap.org" in url:
            q = (params or {}).get("q", "")
            coords = {"Chennai": (13.0827, 80.2707), "Madurai": (9.9252, 78.1198)}.get(
                q, (13.0827, 80.2707)
            )
            return _FakeResponse(
                [{"display_name": f"{q}, Tamil Nadu, India", "lat": coords[0], "lon": coords[1]}]
            )
        if "router.project-osrm.org" in url:
            return _FakeResponse({"routes": [{"distance": 462000.0, "duration": 27000.0}]})
        return _FakeResponse({}, status_code=404)


def test_supabase_connector_and_langchain_runnable_pipeline() -> None:
    unconfigured = SupabaseConnector(config=SupabaseConfig())
    assert unconfigured.status()["configured"] is False
    with pytest.raises(RuntimeError, match="not configured"):
        unconfigured.select("starv_knowledge")

    store: list[dict] = [{"topic": "StarV", "summary": "Personal AI"}]
    cfg = SupabaseConfig(url="https://demo.supabase.co", anon_or_service_key="demo_key")
    connector = SupabaseConnector(config=cfg, client_factory=lambda timeout=10.0: _FakeSupabaseClient(store))

    rows = connector.select("starv_knowledge")
    assert len(rows) == 1
    upserted = connector.upsert("starv_knowledge", {"topic": "Ollama", "summary": "Local LLM"})
    assert len(upserted) == 1
    rpc_out = connector.rpc("match_docs", {"query": "StarV"})
    assert rpc_out["ok"] is True

    pipe = StarVRunnable(lambda x: x + 1) | (lambda x: x * 10)
    assert pipe.invoke(2) == 30

    chain = StarVResearchChain(
        supabase=connector,
        research_fn=lambda q: {"answer": f"Verified notes for {q}", "sources": ["https://example.org"], "verified": True},
        critic_fn=lambda st: {**st, "audited": True},
    )
    out = chain.invoke("LangChain", sync_to_supabase=True)
    assert out["audited"] is True
    assert out["supabase_synced"] is True
    assert out["supabase_status"].startswith("matched:")


def test_google_maps_and_live_tracker() -> None:
    maps = GoogleMapsConnector(api_key="", client_factory=lambda timeout=10.0: _FakeMapsHttpClient())
    place = maps.query("Map of Chennai")
    assert place is not None
    assert place.mode == "place"
    assert place.coordinates is not None and round(place.coordinates["lat"], 2) == 13.08
    assert "google.com/maps/search" in place.google_maps_url

    route = maps.query("Directions from Chennai to Madurai")
    assert route is not None
    assert route.mode == "directions"
    assert route.distance_km == 462.0
    assert "google.com/maps/dir" in route.google_maps_url

    tracker = LiveDataTracker(realtime_provider=RealTimeDataProvider(), maps_connector=maps)
    snap = tracker.track_once(["What time is it right now?"])
    assert len(tracker.history) == 1
    assert snap["items"][0]["category"] == "datetime"


def test_hallucination_guard_claude_research_and_astra_agent() -> None:
    report = HallucinationGuardPipeline.audit_draft(
        "Python supports dynamic typing and automatic memory management. Mars penguins run PostgreSQL clusters.",
        ["Python uses dynamic typing and automatic memory management for developer productivity."],
        sources=["https://docs.python.org"],
    )
    assert report.supported_sentences and report.unverified_sentences
    assert "Unverified claims flagged" in report.annotated_answer

    class _FakeRec:
        page_text = "Supabase provides Postgres database, auth, and REST endpoints."
        final_url = "https://supabase.com/docs"

    class _FakeCollector:
        def collect(self, q):
            return [_FakeRec()]

    claude = ClaudeStyleResearchAgent(evidence_collector=_FakeCollector())
    res = claude.research("What is Supabase")
    assert res["verified"] is True
    assert "https://supabase.com/docs" in res["sources"]

    class _FakeObserver:
        def observe(self, run_ocr=True):
            from tools.vision_desktop_browser import ScreenObservation

            return ScreenObservation(
                width=1280,
                height=720,
                capture_backend="mss",
                vision_backend="numpy_gradient_fallback",
                ocr_backend="unavailable",
                active_window="StarV HUD",
                mean_brightness=88.5,
                edge_density=0.12,
                detected_regions=[{"x": 0, "y": 0, "width": 200, "height": 100}],
                extracted_text="Welcome to StarV",
            )

    astra = AstraMultimodalAgent(
        screen_observer=_FakeObserver(),
        live_tracker=LiveDataTracker(realtime_provider=RealTimeDataProvider()),
        research_agent=claude,
    )
    plan = astra.observe_and_plan("What is today's date?", capture_screen=True, include_realtime=True)
    assert plan["screen_observation"]["active_window"] == "StarV HUD"
    assert plan["realtime_snapshot"]["items"][0]["category"] == "datetime"


def test_vision_desktop_browser_and_permissions() -> None:
    # Build synthetic image with sharp white rectangle -> edge region detector finds regions cleanly.
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[20:80, 30:110] = 240

    analyzer = VisionAnalyzer()
    analysis = analyzer.analyze_image(img)
    assert analysis["mean_brightness"] > 0
    assert analysis["edge_density"] > 0
    assert len(analysis["regions"]) >= 1

    perms = PermissionManager()
    orig_cc = perms.is_allowed("Computer Control")
    orig_wr = perms.is_allowed("Web Research")
    try:
        perms.deny("Computer Control")
        observer = ScreenObserver(permissions=perms)
        with pytest.raises(PermissionError, match="Computer Control"):
            observer.observe(run_ocr=False)

        perms.allow("Computer Control")
        class _FakeCapture:
            def available_backend(self):
                return "fake_mss"

            def capture(self, monitor_index=1):
                return CapturedFrame(width=160, height=120, backend="fake_mss", captured_at="now", array=img)

        observer_ok = ScreenObserver(permissions=perms, capture_engine=_FakeCapture())  # type: ignore[arg-type]
        obs = observer_ok.observe(run_ocr=False)
        assert obs.width == 160 and obs.height == 120
        assert obs.capture_backend == "fake_mss"

        perms.deny("Web Research")
        browser = BrowserController(permissions=perms)
        with pytest.raises(PermissionError, match="Web Research"):
            browser.inspect_url("https://example.com")
    finally:
        if orig_cc:
            perms.allow("Computer Control")
        else:
            perms.deny("Computer Control")
        if orig_wr:
            perms.allow("Web Research")
        else:
            perms.deny("Web Research")

    assert isinstance(DesktopController.capabilities(), dict)


def test_suite_api_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(api_server.app)

    cap_res = client.get("/api/capabilities/suite")
    assert cap_res.status_code == 200
    body = cap_res.json()
    assert "supabase_langchain" in body
    assert "google_maps" in body
    assert "vision_desktop_browser" in body
    assert "research_and_astra" in body

    monkeypatch.setattr(
        api_server.personal_ai,
        "maps",
        GoogleMapsConnector(api_key="", client_factory=lambda timeout=10.0: _FakeMapsHttpClient()),
    )
    map_res = client.get("/api/maps/query?q=Directions%20from%20Chennai%20to%20Madurai")
    assert map_res.status_code == 200
    assert map_res.json()["distance_km"] == 462.0

    assert client.post("/api/research/claude", json={"query": "LangChain"}).status_code == 401
    assert client.get("/api/screen/observe").status_code == 401
