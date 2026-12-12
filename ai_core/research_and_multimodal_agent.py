"""Hallucination Critique, Claude-Style Structured Research, and Astra-Style Multimodal Local Agent."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class CritiqueReport:
    """Result of cross-checking a draft answer against verified evidence."""

    verified: bool
    confidence: float
    supported_sentences: list[str]
    unverified_sentences: list[str]
    annotated_answer: str


class HallucinationGuardPipeline:
    """Separates evidence-backed claims from unverified hypotheses (hallucination critic)."""

    _COMMON_WORDS = frozenset({
        "about", "after", "could", "first", "found", "great", "other", "should",
        "since", "state", "still", "their", "there", "these", "thing", "think",
        "those", "through", "today", "under", "using", "where", "which", "while",
        "would",
    })

    @classmethod
    def audit_draft(
        cls,
        draft_answer: str,
        evidence_texts: list[str],
        *,
        sources: list[str] | None = None,
    ) -> CritiqueReport:
        raw = str(draft_answer or "").strip()
        if not raw:
            return CritiqueReport(
                verified=False,
                confidence=0.0,
                supported_sentences=[],
                unverified_sentences=[],
                annotated_answer="No candidate answer was produced to verify.",
            )

        evidence_blob = " ".join(str(t or "") for t in evidence_texts).lower()
        evidence_tokens = {
            tok for tok in re.findall(r"[a-z0-9]{3,}|[\u0b80-\u0bff]{2,}", evidence_blob)
        }

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
        supported: list[str] = []
        unverified: list[str] = []

        for sent in sentences:
            tokens = [
                tok
                for tok in re.findall(r"[a-z0-9]{4,}|[\u0b80-\u0bff]{2,}", sent.lower())
                if tok not in cls._COMMON_WORDS
            ]
            if not tokens:
                supported.append(sent)
                continue
            matches = sum(1 for tok in set(tokens) if tok in evidence_tokens)
            ratio = matches / max(1, len(set(tokens)))
            if ratio >= 0.35:
                supported.append(sent)
            else:
                unverified.append(sent)

        total = len(supported) + len(unverified)
        conf = round(len(supported) / max(1, total), 2)
        verified = bool(supported) and conf >= 0.5

        parts: list[str] = []
        if supported:
            parts.append(" ".join(supported))
        if unverified:
            parts.append(
                "[Unverified claims flagged by Hallucination Guard — no supporting source match]: "
                + " ".join(unverified)
            )
        if sources:
            parts.append("Sources:\n" + "\n".join(f"[{i}] {u}" for i, u in enumerate(sources[:4], 1)))

        return CritiqueReport(
            verified=verified,
            confidence=conf,
            supported_sentences=supported,
            unverified_sentences=unverified,
            annotated_answer="\n\n".join(parts).strip(),
        )


class ClaudeStyleResearchAgent:
    """Multi-step structured research workflow: decompose -> gather -> critique -> cite."""

    def __init__(
        self,
        *,
        evidence_collector: Any = None,
        realtime_provider: Any = None,
        maps_connector: Any = None,
        ollama_client: Any = None,
    ) -> None:
        self.evidence_collector = evidence_collector
        self.realtime_provider = realtime_provider
        self.maps_connector = maps_connector
        self.ollama_client = ollama_client

    @staticmethod
    def decompose_question(question: str) -> list[str]:
        cleaned = " ".join(str(question or "").strip().split())
        if not cleaned:
            return []
        queries = [cleaned]
        stripped = re.sub(
            r"^(?:please\s+)?(?:research|explain|compare|analyze|what is|how does)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(" ?!.")
        if stripped and stripped.lower() != cleaned.lower():
            queries.append(stripped)
        parts = [p.strip(" ?!.") for p in re.split(r"\b(?:vs|versus|and|compared to)\b", stripped, flags=re.IGNORECASE) if len(p.strip()) >= 3]
        for p in parts:
            if p.lower() not in {q.lower() for q in queries}:
                queries.append(p)
        return queries[:3]

    def research(self, question: str) -> dict[str, Any]:
        sub_queries = self.decompose_question(question)
        evidence_chunks: list[str] = []
        sources: list[str] = []

        if self.maps_connector is not None:
            q_low = question.lower()
            if any(k in q_low for k in ("map of", "directions", "distance from", "coordinates of")):
                m_res = self.maps_connector.query(question)
                if m_res is not None:
                    evidence_chunks.append(m_res.summary)
                    sources.append(m_res.google_maps_url)

        if self.realtime_provider is not None and self.realtime_provider.classify_realtime_category(question):
            rt_res = self.realtime_provider.fetch(question)
            if rt_res is not None:
                evidence_chunks.append(rt_res.summary)
                sources.extend(rt_res.sources)

        if self.evidence_collector is not None:
            seen = {s.rstrip("/").lower() for s in sources}
            for sq in sub_queries:
                try:
                    recs = self.evidence_collector.collect(sq) or []
                except Exception:
                    continue
                for rec in recs:
                    txt = str(getattr(rec, "page_text", "") or getattr(rec, "search_snippet", "") or "").strip()
                    url = str(getattr(rec, "final_url", "") or getattr(rec, "source_url", "") or "").strip()
                    if txt:
                        evidence_chunks.append(txt[:1000])
                    if url and url.rstrip("/").lower() not in seen:
                        seen.add(url.rstrip("/").lower())
                        sources.append(url)
                if evidence_chunks and len(sources) >= 2:
                    break

        if not evidence_chunks:
            return {
                "question": question,
                "sub_queries": sub_queries,
                "verified": False,
                "confidence": 0.0,
                "sources": [],
                "answer": (
                    "Structured Research Status: No verified online evidence could be collected "
                    "for this query yet. Enable Web Research and check connectivity."
                ),
            }

        draft = "\n".join(chunk.splitlines()[0][:360] for chunk in evidence_chunks[:3])
        if self.ollama_client is not None and getattr(self.ollama_client, "is_available", lambda: False)():
            try:
                prompt = (
                    f"Question: {question}\n\n"
                    f"Collected Evidence:\n" + "\n---\n".join(evidence_chunks[:3]) + "\n\n"
                    "Synthesize a clear, structured, strictly evidence-backed answer without inventing unstated facts."
                )
                llm_draft = self.ollama_client.chat(prompt, temperature=0.1).strip()
                if llm_draft:
                    draft = llm_draft
            except Exception:
                pass

        critique = HallucinationGuardPipeline.audit_draft(
            draft,
            evidence_chunks,
            sources=sources,
        )
        return {
            "question": question,
            "sub_queries": sub_queries,
            "verified": critique.verified,
            "confidence": critique.confidence,
            "sources": sources[:4],
            "answer": critique.annotated_answer,
        }


class AstraMultimodalAgent:
    """Local StarV live multimodal agent architecture combining Vision + Real-Time + Safe Control."""

    def __init__(
        self,
        *,
        screen_observer: Any = None,
        live_tracker: Any = None,
        research_agent: ClaudeStyleResearchAgent | None = None,
        desktop_controller: Any = None,
        browser_controller: Any = None,
    ) -> None:
        self.screen_observer = screen_observer
        self.live_tracker = live_tracker
        self.research_agent = research_agent or ClaudeStyleResearchAgent()
        self.desktop_controller = desktop_controller
        self.browser_controller = browser_controller

    def observe_and_plan(
        self,
        goal: str,
        *,
        capture_screen: bool = False,
        include_realtime: bool = True,
    ) -> dict[str, Any]:
        observation_payload: dict[str, Any] | None = None
        if capture_screen and self.screen_observer is not None:
            obs = self.screen_observer.observe(run_ocr=True)
            observation_payload = {
                "resolution": f"{obs.width}x{obs.height}",
                "active_window": obs.active_window,
                "vision_backend": obs.vision_backend,
                "ocr_backend": obs.ocr_backend,
                "regions_detected": len(obs.detected_regions),
                "extracted_text_preview": obs.extracted_text[:400],
            }

        realtime_snapshot: dict[str, Any] | None = None
        if include_realtime and self.live_tracker is not None:
            realtime_snapshot = self.live_tracker.track_once([goal])

        steps = [
            "1. Observe active context (screen state + real-time telemetry).",
            "2. Cross-verify facts via HallucinationGuardPipeline before reporting.",
            "3. Propose explicit desktop/browser actions only when permission checks pass.",
        ]
        return {
            "goal": goal,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "screen_observation": observation_payload,
            "realtime_snapshot": realtime_snapshot,
            "recommended_plan": steps,
            "execution_mode": "local_supervised",
        }
