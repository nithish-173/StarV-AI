from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx


PREFERRED_MODEL_FAMILIES: tuple[str, ...] = (
    "qwen4",
    "qwen3",
    "qwen2.5",
    "llama3.3",
    "llama3.2",
    "gemma3",
    "deepseek-r1",
    "mistral",
    "llama3.1",
)


def strip_thinking_tags(text: str) -> str:
    """Strip inline <think>...</think> or dangling reasoning preambles from model replies."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
    lower = cleaned.lower()
    if "</think>" in lower:
        idx = lower.rfind("</think>")
        tail = cleaned[idx + len("</think>") :].strip()
        if tail:
            cleaned = tail
    return cleaned


class OllamaError(RuntimeError):
    """Base exception for local Ollama REST integration errors."""


class OllamaUnavailableError(OllamaError):
    """Raised when the local Ollama daemon cannot be reached or has no models."""


def normalize_ollama_host(host: str | None = None) -> str:
    raw = str(
        host
        or os.environ.get("STARV_OLLAMA_HOST")
        or os.environ.get("OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    ).strip()
    if not raw:
        raw = "http://127.0.0.1:11434"
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


class OllamaClient:
    """Lightweight REST client for Ollama's latest local API (/api/version, /api/tags, /api/chat)."""

    def __init__(
        self,
        host: str | None = None,
        model: str | None = None,
        timeout: float = 240.0,
        probe_timeout: float = 1.5,
        cache_ttl: float = 5.0,
        client_factory: Any = None,
    ) -> None:
        self.host = normalize_ollama_host(host)
        env_model = os.environ.get("STARV_OLLAMA_MODEL", "").strip()
        chosen = str(model or env_model).strip()
        self.model: str | None = None if chosen.lower() in {"", "auto", "latest"} else chosen
        self.timeout = float(timeout)
        self.probe_timeout = float(probe_timeout)
        self.cache_ttl = float(cache_ttl)
        self._client_factory = client_factory
        self._last_probe_at: float = 0.0
        self._last_available: bool | None = None
        self._last_version: str | None = None
        self._last_models: list[dict[str, Any]] = []
        self._last_error: str | None = None

    def _http_client(self, timeout: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(timeout=timeout)
        return httpx.Client(base_url=self.host, timeout=timeout)

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        effective_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with self._http_client(effective_timeout) as client:
                if method.upper() == "GET":
                    response = client.get(path)
                else:
                    response = client.post(path, json=payload or {})
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise OllamaError(f"Unexpected Ollama JSON response type for {path}")
                return data
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"Ollama request failed ({method} {path}): {exc}") from exc

    def get_version(self, timeout: float | None = None) -> str | None:
        data = self._request_json(
            "GET",
            "/api/version",
            timeout=self.probe_timeout if timeout is None else timeout,
        )
        version = str(data.get("version") or "").strip()
        return version or None

    def list_models(self, timeout: float | None = None) -> list[dict[str, Any]]:
        data = self._request_json(
            "GET",
            "/api/tags",
            timeout=self.probe_timeout if timeout is None else timeout,
        )
        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            return []
        models: list[dict[str, Any]] = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if not name:
                continue
            models.append(
                {
                    "name": name,
                    "model": str(item.get("model") or name).strip(),
                    "modified_at": str(item.get("modified_at") or "").strip(),
                    "size": int(item.get("size") or 0),
                    "digest": str(item.get("digest") or "").strip(),
                    "details": dict(item.get("details") or {})
                    if isinstance(item.get("details"), dict)
                    else {},
                }
            )
        return models

    @staticmethod
    def _rank_model_tuple(entry: dict[str, Any]) -> tuple[int, str, str]:
        name = str(entry.get("name") or "").lower()
        family_rank = len(PREFERRED_MODEL_FAMILIES)
        for idx, prefix in enumerate(PREFERRED_MODEL_FAMILIES):
            if name == prefix or name.startswith(f"{prefix}:") or name.startswith(f"{prefix}-"):
                family_rank = idx
                break
        modified_at = str(entry.get("modified_at") or "")
        # Lower rank index first; newest modified_at preferred among same family.
        return (family_rank, "" if modified_at else "z", name)

    @classmethod
    def pick_best_model(
        cls,
        models: list[dict[str, Any]],
        preferred: str | None = None,
    ) -> str | None:
        if not models:
            return preferred.strip() if preferred and preferred.strip() else None
        names = [str(m.get("name") or "").strip() for m in models if str(m.get("name") or "").strip()]
        if preferred and preferred.strip():
            pref = preferred.strip()
            if pref in names:
                return pref
            pref_lower = pref.lower()
            for candidate in names:
                if candidate.lower() == pref_lower or candidate.lower().startswith(f"{pref_lower}:"):
                    return candidate
        # Sort by preferred family first, then newest modified_at descending, then name.
        sorted_entries = sorted(
            models,
            key=lambda e: (
                cls._rank_model_tuple(e)[0],
                # Invert timestamp sort via negative ordinal string helper is unnecessary if we pre-sort by modified_at desc
                cls._rank_model_tuple(e)[2],
            ),
        )
        # Re-sort stably: first descending modified_at, then ascending family rank.
        by_recent = sorted(
            sorted_entries,
            key=lambda e: str(e.get("modified_at") or ""),
            reverse=True,
        )
        by_family = sorted(by_recent, key=lambda e: cls._rank_model_tuple(e)[0])
        return str(by_family[0].get("name") or "").strip() or None

    def select_latest_model(self, preferred: str | None = None) -> str | None:
        models = self.list_models()
        chosen = self.pick_best_model(models, preferred=preferred or self.model)
        if chosen:
            self.model = chosen
        return chosen

    def is_available(self, force_refresh: bool = False) -> bool:
        now = time.monotonic()
        if (
            not force_refresh
            and self._last_available is not None
            and (now - self._last_probe_at) < self.cache_ttl
        ):
            return self._last_available
        try:
            version = self.get_version(timeout=self.probe_timeout)
            models = self.list_models(timeout=self.probe_timeout)
            self._last_version = version
            self._last_models = models
            if models and (not self.model or self.model not in {m["name"] for m in models}):
                picked = self.pick_best_model(models, preferred=self.model)
                if picked:
                    self.model = picked
            self._last_available = True
            self._last_error = None
        except Exception as exc:
            self._last_available = False
            self._last_version = None
            self._last_models = []
            self._last_error = str(exc)
        self._last_probe_at = now
        return bool(self._last_available)

    def invalidate_cache(self) -> None:
        self._last_probe_at = 0.0
        self._last_available = None

    def configure(
        self,
        host: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        if host is not None and str(host).strip():
            self.host = normalize_ollama_host(host)
        if model is not None:
            cleaned = str(model).strip()
            self.model = None if cleaned.lower() in {"", "auto", "latest"} else cleaned
        self.invalidate_cache()
        return self.status(force_refresh=True)

    def status(self, force_refresh: bool = False) -> dict[str, Any]:
        available = self.is_available(force_refresh=force_refresh)
        return {
            "available": available,
            "host": self.host,
            "version": self._last_version,
            "selected_model": self.model,
            "models": [dict(m) for m in self._last_models],
            "model_count": len(self._last_models),
            "error": self._last_error,
        }

    def chat(
        self,
        prompt: str,
        system: str | None = None,
        model: str | None = None,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        text = str(prompt or "").strip()
        if not text:
            return ""
        target_model = str(model or self.model or "").strip()
        if not target_model:
            target_model = self.select_latest_model() or ""
        if not target_model:
            raise OllamaUnavailableError(
                "No Ollama model is installed locally. Pull a model (e.g. `ollama pull qwen3:4b`) first."
            )

        messages: list[dict[str, str]] = []
        if system and str(system).strip():
            messages.append({"role": "system", "content": str(system).strip()})
        if history:
            for item in history:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "user").strip()
                content = str(item.get("content") or "").strip()
                if role in {"system", "user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        user_content = text
        if "qwen3" in target_model.lower() and "/no_think" not in text.lower() and "/think" not in text.lower():
            user_content = f"{text}\n/no_think"
        messages.append({"role": "user", "content": user_content})

        options: dict[str, Any] = {"temperature": float(temperature)}
        if max_tokens is not None and int(max_tokens) > 0:
            options["num_predict"] = int(max_tokens)

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": options,
        }
        data = self._request_json("POST", "/api/chat", payload=payload, timeout=self.timeout)
        message = data.get("message")
        if isinstance(message, dict):
            reply = strip_thinking_tags(str(message.get("content") or ""))
            if reply:
                return reply
        fallback_reply = strip_thinking_tags(str(data.get("response") or ""))
        if fallback_reply:
            return fallback_reply
        raise OllamaError(f"Ollama /api/chat returned empty content for model '{target_model}'")

    def generate(
        self,
        prompt: str,
        max_length: int = 220,
        temperature: float = 0.2,
        **_: Any,
    ) -> str:
        return self.chat(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_length,
        )
