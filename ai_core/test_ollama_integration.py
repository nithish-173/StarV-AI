from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_core.inference import InferenceEngine
from ai_core.ollama_client import (
    OllamaClient,
    OllamaUnavailableError,
    normalize_ollama_host,
    strip_thinking_tags,
)
from ai_core.personal_ai import StarV
from web import api_server


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=httpx.Request("GET", "http://127.0.0.1:11434"),
                response=httpx.Response(self.status_code),
            )

    def json(self) -> dict:
        return self._payload


class _FakeHttpClient:
    def __init__(self, recorder: list[tuple[str, str, dict | None]]) -> None:
        self._recorder = recorder

    def __enter__(self) -> "_FakeHttpClient":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def get(self, path: str) -> _FakeResponse:
        self._recorder.append(("GET", path, None))
        if path == "/api/version":
            return _FakeResponse({"version": "0.9.5"})
        if path == "/api/tags":
            return _FakeResponse(
                {
                    "models": [
                        {
                            "name": "mistral:latest",
                            "modified_at": "2026-10-01T10:00:00Z",
                            "size": 4100000000,
                        },
                        {
                            "name": "qwen3:8b",
                            "modified_at": "2026-12-01T10:00:00Z",
                            "size": 5200000000,
                        },
                        {
                            "name": "llama3.2:3b",
                            "modified_at": "2026-11-01T10:00:00Z",
                            "size": 2100000000,
                        },
                    ]
                }
            )
        return _FakeResponse({}, status_code=404)

    def post(self, path: str, json: dict | None = None) -> _FakeResponse:
        self._recorder.append(("POST", path, json))
        if path == "/api/chat":
            model = (json or {}).get("model")
            prompt = ((json or {}).get("messages") or [{}])[-1].get("content", "")
            return _FakeResponse(
                {
                    "model": model,
                    "message": {
                        "role": "assistant",
                        "content": f"Here is Python code for {prompt}:\n```python\nprint('hello from ollama')\n```",
                    },
                }
            )
        return _FakeResponse({}, status_code=404)


def test_normalize_ollama_host() -> None:
    assert normalize_ollama_host("127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert normalize_ollama_host("http://localhost:11434/") == "http://localhost:11434"


def test_strip_thinking_tags_handles_inline_and_dangling_qwen_thoughts() -> None:
    assert strip_thinking_tags("<think>internal step</think>\n\nFinal answer.") == "Final answer."
    assert strip_thinking_tags("Let me think carefully.\n</think>\n\nClean reply.") == "Clean reply."
    assert strip_thinking_tags("Already clean.") == "Already clean."


def test_ollama_client_selects_latest_model_and_chats() -> None:
    calls: list[tuple[str, str, dict | None]] = []
    client = OllamaClient(client_factory=lambda timeout=30.0: _FakeHttpClient(calls))

    status = client.status(force_refresh=True)
    assert status["available"] is True
    assert status["version"] == "0.9.5"
    assert status["selected_model"] == "qwen3:8b"
    assert status["model_count"] == 3

    reply = client.chat("quicksort", system="Be concise.")
    assert "```python" in reply
    assert any(method == "POST" and path == "/api/chat" for method, path, _ in calls)
    chat_payload = [payload for method, path, payload in calls if path == "/api/chat"][-1]
    assert chat_payload is not None
    assert chat_payload["model"] == "qwen3:8b"
    assert chat_payload["stream"] is False
    assert chat_payload["messages"][-1]["content"].endswith("/no_think")


def test_ollama_client_offline_reports_unavailable() -> None:
    def _failing_factory(timeout: float = 1.5):
        class _FailClient:
            def __enter__(self):
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def get(self, path: str):
                raise httpx.ConnectError("connection refused")

        return _FailClient()

    client = OllamaClient(client_factory=_failing_factory)
    assert client.is_available(force_refresh=True) is False
    with pytest.raises(OllamaUnavailableError):
        client.get_version()


def test_inference_engine_ollama_version_and_default_preserved() -> None:
    default_engine = InferenceEngine()
    assert default_engine.version != "ollama"

    calls: list[tuple[str, str, dict | None]] = []
    ollama_engine = InferenceEngine(version="ollama:qwen3:8b")
    assert ollama_engine.version == "ollama"
    assert ollama_engine.version_name == "Ollama (qwen3:8b)"
    ollama_engine.ollama_client = OllamaClient(
        model="qwen3:8b",
        client_factory=lambda timeout=30.0: _FakeHttpClient(calls),
    )
    out = ollama_engine.generate("hello")
    assert "hello from ollama" in out


def test_starv_ollama_answering_and_graceful_fallback() -> None:
    starv = StarV()
    calls: list[tuple[str, str, dict | None]] = []
    starv.ollama = OllamaClient(client_factory=lambda timeout=30.0: _FakeHttpClient(calls))
    starv.configure_ollama(enabled=True)

    reply = starv.answer("Write Python code for quicksort")
    assert "```python" in reply

    # Verify clean fallback when Ollama fails during generation.
    def _broken_chat(*args, **kwargs):
        raise OllamaUnavailableError("daemon stopped")

    starv.ollama.chat = _broken_chat  # type: ignore[method-assign]
    fallback_reply = starv.answer("What is photosynthesis?")
    assert isinstance(fallback_reply, str) and len(fallback_reply) > 0

    assert StarV._is_kb_reference_relevant(
        "Explain HTTP cookies in 2 crisp sentences.",
        "Fortune cookies and Doritos Chili Heatwave crisps.",
    ) is False
    assert StarV._is_kb_reference_relevant(
        "What is Java?",
        "Java is an object-oriented programming language running on the JVM.",
    ) is True

    prose_boxed = "Here is the answer:\n```\nPhotosynthesis converts sunlight into chemical energy.\n```"
    unwrapped = StarV._format_code_blocks("What is photosynthesis?", prose_boxed)
    assert "```" not in unwrapped
    assert "Photosynthesis converts sunlight" in unwrapped

    markdown_prose = "```markdown\nLangChain is a framework for building models from multiple components and tools of any type.\n```"
    unwrapped_md = StarV._format_code_blocks("What is LangChain?", markdown_prose)
    assert "```" not in unwrapped_md
    assert "LangChain is a framework" in unwrapped_md

    code_reply = "```python\ndef add(a, b):\n    return a + b\n```"
    kept_code = StarV._format_code_blocks("Write python add function", code_reply)
    assert kept_code.startswith("```python")
    assert "return a + b" in kept_code


def test_ollama_api_endpoints_auth_and_ssrf_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict | None]] = []
    monkeypatch.setattr(
        api_server.personal_ai,
        "ollama",
        OllamaClient(client_factory=lambda timeout=30.0: _FakeHttpClient(calls)),
    )
    monkeypatch.setattr(api_server.personal_ai, "use_ollama", False)

    client = TestClient(api_server.app)

    res = client.get("/api/llm/ollama/status?refresh=true")
    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert body["enabled"] is False
    assert body["selected_model"] == "qwen3:8b"

    unauth = client.post("/api/llm/ollama/config", json={"enabled": True})
    assert unauth.status_code == 401

    monkeypatch.setattr(api_server, "authenticated_user_id", lambda request: 1)

    ssrf = client.post(
        "/api/llm/ollama/config",
        json={"enabled": True, "host": "http://example.com:11434"},
    )
    assert ssrf.status_code == 422

    ok = client.post(
        "/api/llm/ollama/config",
        json={"enabled": True, "model": "llama3.2:3b", "host": "http://127.0.0.1:11434"},
    )
    assert ok.status_code == 200
    updated = ok.json()
    assert updated["enabled"] is True
    assert updated["selected_model"] == "llama3.2:3b"
