"""LangChain-compatible Runnable orchestration + Supabase PostgREST/SDK connector for StarV."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Callable

import httpx


def _pkg_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass(frozen=True)
class SupabaseConfig:
    """Configuration for connecting StarV to a Supabase project."""

    url: str = ""
    anon_or_service_key: str = ""
    access_token: str = ""
    schema: str = "public"
    timeout: float = 10.0

    @classmethod
    def from_env(cls) -> "SupabaseConfig":
        return cls(
            url=os.environ.get("SUPABASE_URL", "").strip().rstrip("/"),
            anon_or_service_key=(
                os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
                or os.environ.get("SUPABASE_SECRET_KEY", "").strip()
                or os.environ.get("SUPABASE_KEY", "").strip()
                or os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
                or os.environ.get("SUPABASE_ANON_KEY", "").strip()
            ),
            access_token=os.environ.get("SUPABASE_ACCESS_TOKEN_JWT", "").strip(),
            schema=os.environ.get("SUPABASE_SCHEMA", "public").strip() or "public",
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.url.startswith(("http://", "https://")) and self.anon_or_service_key)


class SupabaseConnector:
    """Connects StarV to Supabase via PostgREST/RPC (httpx) or official supabase SDK when installed."""

    def __init__(
        self,
        config: SupabaseConfig | None = None,
        client_factory: Any = None,
    ) -> None:
        self.config = config or SupabaseConfig.from_env()
        self._client_factory = client_factory
        self.access_token: str = self.config.access_token
        self.user_id: str | None = os.environ.get("SUPABASE_USER_ID", "").strip() or None

    @property
    def can_write(self) -> bool:
        key = self.config.anon_or_service_key
        is_secret = key.startswith("sb_secret_") or bool(os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip())
        has_user_jwt = bool(self.access_token and self.access_token.count(".") == 2)
        return bool(self.config.is_configured and (is_secret or has_user_jwt))

    def set_access_token(self, token: str, user_id: str | None = None) -> None:
        self.access_token = str(token or "").strip()
        if user_id is not None:
            self.user_id = str(user_id).strip() or None

    def sign_in_with_password(self, email: str, password: str) -> dict[str, Any]:
        """Authenticate via Supabase Auth REST using the publishable key to obtain an RLS JWT."""
        self._require_config()
        url = f"{self.config.url}/auth/v1/token"
        headers = {
            "apikey": self.config.anon_or_service_key,
            "Content-Type": "application/json",
        }
        with self._http_client() as client:
            resp = client.post(
                url,
                params={"grant_type": "password"},
                json={"email": str(email).strip(), "password": str(password)},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        token = str(data.get("access_token") or "").strip()
        uid = str(((data.get("user") or {}).get("id")) or "").strip() or None
        if token:
            self.set_access_token(token, user_id=uid)
        return data

    def sign_up_with_password(self, email: str, password: str) -> dict[str, Any]:
        """Register a Supabase Auth user via publishable key and store session JWT if active."""
        self._require_config()
        url = f"{self.config.url}/auth/v1/signup"
        headers = {
            "apikey": self.config.anon_or_service_key,
            "Content-Type": "application/json",
        }
        with self._http_client() as client:
            resp = client.post(
                url,
                json={"email": str(email).strip(), "password": str(password)},
                headers=headers,
            )
            resp.raise_for_status()
            data = resp.json()
        token = str(data.get("access_token") or "").strip()
        uid = str(((data.get("user") or {}).get("id")) or "").strip() or None
        if token:
            self.set_access_token(token, user_id=uid)
        return data

    def sign_out(self) -> None:
        """Clear the active Supabase Auth user JWT from memory."""
        self.access_token = ""
        self.user_id = None

    def invoke_edge_function(
        self,
        slug: str,
        payload: dict[str, Any] | None = None,
        *,
        method: str = "POST",
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call a deployed Supabase Edge Function using current auth headers."""
        self._require_config()
        clean_slug = str(slug or "").strip().strip("/")
        if not clean_slug or "/" in clean_slug:
            raise ValueError("Invalid Supabase Edge Function slug.")
        url = f"{self.config.url}/functions/v1/{clean_slug}"
        verb = str(method or "POST").strip().upper()
        with self._http_client() as client:
            if verb == "GET":
                resp = client.get(url, params=params or {}, headers=self._headers())
            else:
                resp = client.post(url, params=params or {}, json=payload or {}, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else {"result": data}

    def status(self) -> dict[str, Any]:
        return {
            "configured": self.config.is_configured,
            "url_set": bool(self.config.url),
            "key_set": bool(self.config.anon_or_service_key),
            "can_write": self.can_write,
            "authenticated_session": bool(self.access_token),
            "schema": self.config.schema,
            "supabase_sdk_installed": _pkg_available("supabase"),
            "langchain_installed": _pkg_available("langchain") or _pkg_available("langchain_core"),
        }

    def _headers(self, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.config.anon_or_service_key,
            "Content-Type": "application/json",
            "Accept-Profile": self.config.schema,
            "Content-Profile": self.config.schema,
        }
        bearer = self.access_token or self.config.anon_or_service_key
        # Only 3-part JWT keys (legacy anon / service_role / authenticated user JWT) are valid Bearer tokens.
        if bearer.count(".") == 2:
            headers["Authorization"] = f"Bearer {bearer}"
        if prefer:
            headers["Prefer"] = prefer
        return headers

    def _http_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(timeout=self.config.timeout)
        return httpx.Client(timeout=self.config.timeout, follow_redirects=True)

    def _require_config(self) -> None:
        if not self.config.is_configured:
            raise RuntimeError(
                "Supabase is not configured. Set SUPABASE_URL and SUPABASE_KEY in .env."
            )

    def select(
        self,
        table: str,
        *,
        columns: str = "*",
        filters: dict[str, str] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query rows from a Supabase table via PostgREST."""
        self._require_config()
        clean_table = str(table or "").strip()
        if not clean_table or "/" in clean_table:
            raise ValueError("Invalid Supabase table name.")
        params: dict[str, str | int] = {"select": columns, "limit": int(limit)}
        if filters:
            for col, expr in filters.items():
                params[str(col)] = str(expr)
        url = f"{self.config.url}/rest/v1/{clean_table}"
        with self._http_client() as client:
            resp = client.get(url, params=params, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []

    def upsert(
        self,
        table: str,
        records: dict[str, Any] | list[dict[str, Any]],
        *,
        on_conflict: str | None = None,
    ) -> list[dict[str, Any]]:
        """Insert or upsert records into a Supabase table cleanly."""
        self._require_config()
        clean_table = str(table or "").strip()
        if not clean_table or "/" in clean_table:
            raise ValueError("Invalid Supabase table name.")
        payload = [records] if isinstance(records, dict) else list(records)
        params: dict[str, str] = {}
        if on_conflict:
            params["on_conflict"] = on_conflict
        url = f"{self.config.url}/rest/v1/{clean_table}"
        with self._http_client() as client:
            resp = client.post(
                url,
                params=params,
                json=payload,
                headers=self._headers(prefer="resolution=merge-duplicates,return=representation"),
            )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else []

    def rpc(self, function_name: str, params: dict[str, Any] | None = None) -> Any:
        """Invoke a Supabase Postgres RPC function (e.g., pgvector similarity search)."""
        self._require_config()
        clean_fn = str(function_name or "").strip()
        if not clean_fn or "/" in clean_fn:
            raise ValueError("Invalid Supabase RPC function name.")
        url = f"{self.config.url}/rest/v1/rpc/{clean_fn}"
        with self._http_client() as client:
            resp = client.post(url, json=params or {}, headers=self._headers())
            resp.raise_for_status()
            return resp.json()


class StarVRunnable:
    """Composable LCEL-style Runnable (`step1 | step2`) backed by langchain_core if present."""

    def __init__(self, fn: Callable[[Any], Any], name: str = "") -> None:
        self._fn = fn
        self.name = name or getattr(fn, "__name__", "step")

    def invoke(self, value: Any) -> Any:
        return self._fn(value)

    def batch(self, values: list[Any]) -> list[Any]:
        return [self.invoke(item) for item in values]

    def __or__(self, other: "StarVRunnable | Callable[[Any], Any]") -> "StarVRunnable":
        next_step = other if isinstance(other, StarVRunnable) else StarVRunnable(other)

        def _chained(value: Any) -> Any:
            return next_step.invoke(self.invoke(value))

        return StarVRunnable(_chained, name=f"{self.name}|{next_step.name}")

    def as_langchain_runnable(self) -> Any:
        """Convert cleanly to langchain_core.runnables.RunnableLambda when installed."""
        if not _pkg_available("langchain_core"):
            return self
        from langchain_core.runnables import RunnableLambda  # type: ignore[import-not-found]

        return RunnableLambda(self._fn)


class StarVResearchChain:
    """LangChain-compatible pipeline: retrieve (Supabase/live) -> synthesize -> audit -> persist."""

    def __init__(
        self,
        *,
        supabase: SupabaseConnector | None = None,
        research_fn: Callable[[str], dict[str, Any]] | None = None,
        critic_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        supabase_table: str = "starv_knowledge",
    ) -> None:
        self.supabase = supabase or SupabaseConnector()
        self.research_fn = research_fn
        self.critic_fn = critic_fn
        self.supabase_table = supabase_table
        self._pipeline = self._build_pipeline()

    def _step_retrieve_supabase(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("query") or "").strip()
        records: list[dict[str, Any]] = []
        supabase_note = "not_configured"
        if self.supabase.config.is_configured and query:
            try:
                records = self.supabase.select(
                    self.supabase_table,
                    filters={"topic": f"ilike.*{query[:60]}*"},
                    limit=5,
                )
                supabase_note = f"matched:{len(records)}"
            except Exception as exc:
                supabase_note = f"error:{type(exc).__name__}"
        return {**state, "supabase_records": records, "supabase_status": supabase_note}

    def _step_research(self, state: dict[str, Any]) -> dict[str, Any]:
        query = str(state.get("query") or "").strip()
        if self.research_fn is not None:
            res = self.research_fn(query)
        else:
            res = {"answer": "", "sources": []}
        return {**state, **res}

    def _step_critic(self, state: dict[str, Any]) -> dict[str, Any]:
        if self.critic_fn is not None:
            return self.critic_fn(state)
        return state

    def _step_sync_supabase(self, state: dict[str, Any]) -> dict[str, Any]:
        if (
            state.get("sync_to_supabase")
            and self.supabase.config.is_configured
            and str(state.get("answer") or "").strip()
        ):
            try:
                self.supabase.upsert(
                    self.supabase_table,
                    {
                        "topic": str(state.get("query") or "")[:200],
                        "summary": str(state.get("answer") or "")[:4000],
                        "sources": state.get("sources") or [],
                        "verified": bool(state.get("verified", False)),
                    },
                    on_conflict="topic",
                )
                state["supabase_synced"] = True
            except Exception as exc:
                state["supabase_synced"] = False
                state["supabase_sync_error"] = f"{type(exc).__name__}: {exc}"
        return state

    def _build_pipeline(self) -> StarVRunnable:
        return (
            StarVRunnable(self._step_retrieve_supabase, "supabase_retrieve")
            | StarVRunnable(self._step_research, "research")
            | StarVRunnable(self._step_critic, "hallucination_guard")
            | StarVRunnable(self._step_sync_supabase, "supabase_sync")
        )

    def invoke(self, query: str, *, sync_to_supabase: bool = False) -> dict[str, Any]:
        return self._pipeline.invoke(
            {"query": str(query or "").strip(), "sync_to_supabase": sync_to_supabase}
        )


def build_langchain_supabase_research_chain(
    *,
    supabase: SupabaseConnector | None = None,
    research_fn: Callable[[str], dict[str, Any]] | None = None,
    critic_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> StarVResearchChain:
    return StarVResearchChain(
        supabase=supabase,
        research_fn=research_fn,
        critic_fn=critic_fn,
    )
