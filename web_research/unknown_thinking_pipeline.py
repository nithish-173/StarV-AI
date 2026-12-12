"""Thinking & multi-source internet research pipeline for unknown StarV questions."""

from __future__ import annotations

import html
import re
from typing import Any

from web_research.answer_composer import compose_answer


_FILLER_RE = re.compile(
    r"^(?:please\s+)?(?:can you|could you|tell me|explain|define|teach me about)\s+",
    re.IGNORECASE,
)

_COMMON_TAIL_TYPO_WORDS = {
    "javaa": "java",
    "pythonn": "python",
    "html55": "html5",
    "csss": "css",
    "sqll": "sql",
    "tamill": "tamil",
    "tanglishh": "tanglish",
}


class UnknownQuestionThinkingPipeline:
    """
    Hallucination-hypothesis + internet collection pipeline for unknown questions.

    1. Generates reasoned search hypotheses from the unknown question (and optional
       local approximate draft without ever presenting ungrounded guesses as facts).
    2. Collects multi-source internet evidence via EvidenceCollector.
    3. Composes an approximate/verified cited answer from collected internet data.
    4. Marks the question RESEARCHED, stores concise verified knowledge into
       KnowledgeRetriever (knowledge.json), and connects concepts in KnowledgeGraph.
    """

    def __init__(
        self,
        unknown_questions: Any = None,
        knowledge_retriever: Any = None,
        knowledge_graph: Any = None,
    ) -> None:
        self.unknown_questions = unknown_questions
        self.knowledge_retriever = knowledge_retriever
        self.knowledge_graph = knowledge_graph

    @staticmethod
    def think_queries(question: str) -> list[str]:
        """Generate up to 3 progressive search queries from raw user phrasing."""
        cleaned = " ".join(str(question or "").strip().split())
        if not cleaned:
            return []

        stripped = _FILLER_RE.sub("", cleaned).strip(" ?!.")
        # Normalize fused common patterns like "worldjava" -> "world java"
        split_fused = re.sub(r"\b([a-z]{3,})(java|python|tamil|sql|html|css)\b", r"\1 \2", stripped, flags=re.IGNORECASE)

        words = split_fused.split()
        repaired_words = [
            _COMMON_TAIL_TYPO_WORDS.get(w.lower(), w)
            for w in words
        ]
        repaired = " ".join(repaired_words)

        # Focused entity form FIRST for "what is X" / "tell me about X" style questions
        queries: list[str] = []
        m = re.match(
            r"^(?:what|who)\s+(?:is|are|was|were)\s+(?:a|an|the)?\s*(.+)$",
            repaired,
            flags=re.IGNORECASE,
        )
        if m:
            topic = m.group(1).strip(" ?!.")
            if topic:
                queries.append(topic)

        for cand in (repaired, stripped, cleaned):
            c = cand.strip()
            if c and c.lower() not in {q.lower() for q in queries}:
                queries.append(c)

        return queries[:3]

    @classmethod
    def build_hallucination_hypotheses(
        cls,
        question: str,
        draft_hypothesis: str | None = None,
    ) -> list[str]:
        """Expand the unknown question with reasoned candidate search angles."""
        queries = cls.think_queries(question)
        seen = {q.lower() for q in queries}

        if isinstance(draft_hypothesis, str) and draft_hypothesis.strip():
            # Keep clean alphanumeric/Tamil content words from the draft to aid search breadth
            # without overriding the core question terms.
            draft_terms = [
                tok
                for tok in re.findall(r"[A-Za-z0-9\u0b80-\u0bff-]{4,}", draft_hypothesis)
                if tok.lower() not in {"that", "this", "with", "from", "about", "which", "would", "could", "there", "their"}
            ]
            if queries and len(draft_terms) >= 2:
                base = queries[-1]
                candidate = f"{base} {' '.join(draft_terms[:2])}".strip()
                if candidate.lower() not in seen and len(candidate) <= 120:
                    queries.append(candidate)
        return queries[:4]

    @staticmethod
    def derive_topic_name(question: str, records: list[Any]) -> str:
        """Pick a crisp topic title for storing learned internet knowledge."""
        for rec in records:
            title = str(getattr(rec, "page_title", "") or getattr(rec, "search_title", "") or "").strip()
            # Clean encyclopedia suffixes such as " - Wikipedia"
            title = re.sub(r"\s*[-|–—]\s*(?:Wikipedia|Simple English Wikipedia).*$", "", title, flags=re.IGNORECASE).strip()
            if title and 2 <= len(title) <= 80:
                return title

        cleaned = _FILLER_RE.sub("", str(question or "").strip()).strip(" ?!.")
        m = re.match(r"^(?:what|who|where|when|how)\s+(?:is|are|was|were|did|does)\s+(?:a|an|the)?\s*(.+)$", cleaned, flags=re.IGNORECASE)
        topic = (m.group(1) if m else cleaned).strip(" ?!.")
        return (topic[:77] + "...") if len(topic) > 80 else (topic or "General Topic")

    @staticmethod
    def _extract_clean_kb_description(answer: str) -> str:
        """Strip citation markers and source footers for concise KB storage."""
        lines = []
        for raw in str(answer or "").splitlines():
            stripped = raw.strip()
            if stripped.lower().startswith("sources:"):
                break
            if stripped.lower().startswith(("research findings for:", "approximate answer (from internet")):
                continue
            cleaned = re.sub(r"\s*\[\d+\]", "", stripped).lstrip("-• ").strip()
            if cleaned:
                lines.append(cleaned)
        summary = " ".join(lines).strip()
        summary = re.sub(r"\s+", " ", summary)
        if len(summary) > 520:
            summary = summary[:517].rsplit(" ", 1)[0].rstrip(",;:") + "."
        return summary

    def _store_and_connect_knowledge(
        self,
        question: str,
        answer: str,
        records: list[Any],
        sources: list[str],
    ) -> dict[str, Any]:
        """Store researched facts in knowledge store and link concepts in KnowledgeGraph."""
        topic_name = self.derive_topic_name(question, records)
        clean_desc = self._extract_clean_kb_description(answer)
        stored = False
        connected_rels = []

        if clean_desc and self.knowledge_retriever is not None and hasattr(self.knowledge_retriever, "upsert_concept"):
            try:
                examples = [question.strip()] + [s for s in sources[:2] if s]
                res = self.knowledge_retriever.upsert_concept(topic_name, clean_desc, examples=examples)
                stored = res is not None
            except Exception:
                stored = False

        if clean_desc and self.knowledge_graph is not None and hasattr(self.knowledge_graph, "connect_topic_concepts"):
            try:
                existing_topics = (
                    list(self.knowledge_retriever.knowledge.keys())
                    if self.knowledge_retriever is not None and isinstance(getattr(self.knowledge_retriever, "knowledge", None), dict)
                    else None
                )
                graph_res = self.knowledge_graph.connect_topic_concepts(
                    topic_name,
                    clean_desc,
                    existing_topics=existing_topics,
                )
                connected_rels = graph_res.get("relationships", []) if isinstance(graph_res, dict) else []
            except Exception:
                connected_rels = []

        return {
            "topic_name": topic_name,
            "stored_in_kb": stored,
            "connected_relationships": len(connected_rels),
        }

    def resolve(
        self,
        question: str,
        *,
        collector: Any,
        draft_hypothesis: str | None = None,
        max_sentences: int = 5,
        persist_knowledge: bool = True,
    ) -> str | None:
        """Think/hypothesize search angles, collect internet data, synthesize approximate/verified answer, and store+connect."""
        queries = self.build_hallucination_hypotheses(question, draft_hypothesis=draft_hypothesis)
        if not queries or collector is None:
            return None

        focus_query = queries[0] if queries else question
        _stop_focus = {
            "what", "who", "when", "where", "why", "how", "is", "are", "was", "were",
            "write", "create", "build", "make", "give", "show", "explain", "describe",
            "define", "simply", "briefly", "clearly", "function", "program", "script",
            "code", "class", "for", "and", "the", "with", "from", "into", "that", "this",
        }
        focus_terms = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9\u0b80-\u0bff]{3,}", focus_query)
            if tok.lower() not in _stop_focus
        }
        q_low = str(question or "").lower()
        wants_python = bool(re.search(r"\bpython\b", q_low))

        def _is_relevant_record(rec) -> bool:
            blob = " ".join([
                str(getattr(rec, "search_title", "") or ""),
                str(getattr(rec, "page_title", "") or ""),
                str(getattr(rec, "search_snippet", "") or ""),
                str(getattr(rec, "page_text", "") or "")[:800],
            ]).lower()
            if wants_python and any(sig in blob for sig in ("$this->", "public function __construct", "<?php")):
                return False
            if focus_terms and not any(t in blob for t in focus_terms):
                return False
            return True

        all_records = []
        seen_urls: set[str] = set()
        for q in queries:
            try:
                batch = collector.collect(q) or []
            except Exception:
                continue
            for rec in batch:
                url = str(getattr(rec, "final_url", "") or getattr(rec, "source_url", "")).strip()
                norm_url = url.rstrip("/").lower()
                if norm_url and norm_url in seen_urls:
                    continue
                if norm_url:
                    seen_urls.add(norm_url)
                if _is_relevant_record(rec):
                    all_records.append(rec)
            usable_now = [r for r in all_records if getattr(r, "page_fetched", False)]
            if usable_now:
                formatted = compose_answer(queries[0] if queries else question, usable_now, max_sentences=max_sentences)
                if formatted and "couldn't find enough relevant fetched evidence" not in formatted.lower():
                    sources = [
                        str(getattr(r, "final_url", "") or getattr(r, "source_url", "")).strip()
                        for r in usable_now
                        if str(getattr(r, "final_url", "") or getattr(r, "source_url", "")).strip()
                    ]
                    self._record_researched(question, formatted, sources, confidence=0.82)
                    if persist_knowledge:
                        self._store_and_connect_knowledge(question, formatted, usable_now, sources)
                    return formatted

        # Approximate synthesis from collected internet snippets when full pages fail/timeout
        snippet_lines: list[str] = []
        snippet_sources: list[str] = []
        scored_records = []
        for rec in all_records:
            snippet = html.unescape(" ".join(str(getattr(rec, "search_snippet", "") or "").split()))
            title = html.unescape(str(getattr(rec, "search_title", "") or getattr(rec, "page_title", "") or "Source").strip())
            url = str(getattr(rec, "final_url", "") or getattr(rec, "source_url", "")).strip()
            if not (snippet and url):
                continue
            blob_low = f"{title} {snippet}".lower()
            hits = sum(1 for t in focus_terms if t in blob_low) if focus_terms else 1
            scored_records.append((hits, rec, title, snippet, url))

        if any(h > 0 for h, *_ in scored_records):
            scored_records = [item for item in scored_records if item[0] > 0]
        elif focus_terms:
            scored_records = []
        scored_records.sort(key=lambda item: item[0], reverse=True)

        selected_records = []
        for idx, (_hits, rec, title, snippet, url) in enumerate(scored_records[:3], start=1):
            snippet_lines.append(f"- {snippet} [{idx}]")
            snippet_sources.append(f"[{idx}] {title} — {url}")
            selected_records.append(rec)

        if snippet_lines:
            answer = "\n".join(
                [
                    f"Research findings for: {question.strip()}",
                    "",
                    *snippet_lines,
                    "",
                    "Sources:",
                    *snippet_sources,
                ]
            )
            urls = [str(getattr(r, "source_url", "")).strip() for r in selected_records if getattr(r, "source_url", "")]
            self._record_researched(question, answer, urls, confidence=0.68)
            if persist_knowledge:
                self._store_and_connect_knowledge(question, answer, selected_records, urls)
            return answer

        return None

    def _record_researched(self, question: str, answer: str, sources: list[str], confidence: float) -> None:
        mgr = self.unknown_questions
        if mgr is None:
            return
        try:
            if hasattr(mgr, "add_question"):
                mgr.add_question(question)
            if hasattr(mgr, "mark_researched"):
                mgr.mark_researched(question, answer, sources=sources, confidence=confidence)
        except Exception:
            pass
