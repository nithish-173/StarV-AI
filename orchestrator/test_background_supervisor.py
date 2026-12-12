from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.background_supervisor import AlwaysOnBackgroundSupervisor
from web import api_server


class _FakeStarV:
    class inference:
        version_name = "StarV BPE-V5"

    class knowledge:
        @staticmethod
        def get_all():
            return [{"q": "hi"}]

    class unknown_questions:
        @staticmethod
        def list_all():
            return []

    class memory:
        @staticmethod
        def get_all_memory():
            return [{"k": "v"}]

    class permissions:
        @staticmethod
        def is_allowed(_perm: str) -> bool:
            return True

    class supabase:
        @staticmethod
        def status():
            return {"configured": True, "can_write": False}

    @staticmethod
    def realtime_status(force_refresh: bool = False):
        return {"web_research_enabled": True, "online_reachable": True}

    @staticmethod
    def ollama_status(force_refresh: bool = False):
        return {"available": True, "enabled": True, "selected_model": "qwen2.5:3b", "version": "0.40.22"}


def test_background_supervisor_runs_continuously_across_all_works() -> None:
    def _failing_eco():
        raise RuntimeError("transient eco db pause")

    sup = AlwaysOnBackgroundSupervisor(
        starv=_FakeStarV(),
        interval_seconds=0.05,
        android_probe=lambda: {"devices": 1, "apk_ready": True},
        self_dev_probe=lambda: {"pending_approvals": 2},
        eco_ai_probe=_failing_eco,
    )
    initial_cycles = sup.get_status()["cycle_count"]
    assert initial_cycles == 1
    assert sup.start() is True
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if sup.get_status()["cycle_count"] >= 3:
                break
            time.sleep(0.04)
        snap = sup.get_status()
        assert snap["background_running"] is True
        assert snap["cycle_count"] >= 3
        assert snap["unified_agent"]["agent_id"] == "main_chat"
        assert len(snap["unified_agent"]["capabilities"]) == 12
        work_ids = {w["work_id"] for w in snap["works"]}
        assert work_ids == {
            "work_1_2",
            "work_3_4",
            "work_5",
            "work_6_7",
            "work_8",
            "work_9",
            "work_10",
            "ollama_llm",
            "realtime_online",
        }
        assert len(snap["cpu"]["cores"]) == 4
        assert len(snap["network"]["waveform"]) >= 12
    finally:
        sup.stop()
    assert sup.is_running is False


def test_background_api_endpoints_and_lifespan(monkeypatch) -> None:
    with TestClient(api_server.app) as client:
        st = client.get("/api/background/status")
        assert st.status_code == 200
        body = st.json()
        assert body["background_running"] is True
        assert len(body["works"]) == 9
        assert "uptime_formatted" in body

        assert client.post("/api/background/run-now").status_code == 401
        monkeypatch.setattr(api_server, "authenticated_user_id", lambda request: 1)
        run_now = client.post("/api/background/run-now")
        assert run_now.status_code == 200
        assert run_now.json()["trigger"] == "manual_api"
