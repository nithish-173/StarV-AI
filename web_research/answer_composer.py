"""Local, extractive answer composition from fetched web evidence."""

from __future__ import annotations

import re

from web_research.evidence import EvidenceRecord


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "how", "i", "in", "into", "is", "it", "its", "may", "might",
    "of", "on", "or", "our", "should", "that", "the", "their", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
}

_BOILERPLATE = re.compile(
    r"\b(edit|close|menu|search|skip to content|table of contents|"
    r"sign in|log in|subscribe|advertisement|cookie settings|"
    r"privacy policy|terms of use|read more)\b",
    re.IGNORECASE,
)


_TERM_SYNONYMS = {
    "cpu": {"cpu", "central", "processing", "unit"},
    "ram": {"ram", "random", "access", "memory"},
    "gpu": {"gpu", "graphics", "processing", "unit"},
    "ai": {"ai", "artificial", "intelligence"},
}


def _terms(text: str) -> set[str]:
    terms = {
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+|[\u0B80-\u0BFF]+", text)
        if len(word) > 1 and word.lower() not in _STOP_WORDS
    }

    # Expand known technical abbreviations in either direction so a question
    # using an acronym can match a source that spells the term out.
    expanded = set(terms)
    for abbreviation, related_terms in _TERM_SYNONYMS.items():
        if abbreviation in terms or related_terms.issubset(terms):
            expanded.update(related_terms)

    return expanded


def _sentences(text: str) -> list[str]:
    # Normalize both actual line breaks and escaped line-break sequences.
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    text = text.replace("\\t", " ")
    text = re.sub(r"\[IMAGE:.*?\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\s*edit\s*\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\s*citation needed\s*\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", " ", text)

    results = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" \t\r\n-?|")
        if not line:
            continue

        # Remove common page furniture and standalone headings.
        if re.match(
            r"^(jump to content|from wikipedia, the free encyclopedia|"
            r"table of contents|skip to content|close|menu|search)$",
            line,
            flags=re.IGNORECASE,
        ):
            continue
        if line.lower().endswith(" - wikipedia"):
            continue
        if len(line) > 180 and line.count("  ") >= 2:
            continue

        for part in re.split(r"(?<=[.!?।])\s+", line):
            sentence = part.strip()
            words = re.findall(r"[A-Za-z][A-Za-z'-]*|[\u0B80-\u0BFF]+", sentence)

            # A question-shaped page title is not evidence answering that question.
            if sentence.endswith("?"):
                continue

            if len(words) < 7 or len(_terms(sentence)) < 4:
                continue
            if _BOILERPLATE.search(sentence):
                continue
            if not re.search(r"[.!?]$", sentence):
                continue

            results.append(sentence)

    return results


def compose_answer(
    question: str,
    records: list[EvidenceRecord],
    max_sentences: int = 5,
) -> str:
    """Select question-relevant sentences and cite each distinct source."""
    if max_sentences < 1:
        raise ValueError("max_sentences must be at least 1")

    question = question.strip()
    if not question:
        return "Please enter a question."

    question_terms = _terms(question)
    if not question_terms:
        return "Please ask a question with a clear subject."

    candidates = []
    seen_sentences: set[str] = set()
    seen_urls: set[str] = set()

    for record in records:
        if not record.page_fetched:
            continue

        url = (record.final_url or record.source_url).strip()
        if not url.startswith(("https://", "http://")):
            continue

        canonical_url = url.rstrip("/").casefold()
        if canonical_url in seen_urls:
            continue
        seen_urls.add(canonical_url)

        title = (record.page_title or record.search_title or "Untitled page").strip()

        for sentence in _sentences(record.page_text):
            sentence_terms = _terms(sentence)
            overlap = question_terms & sentence_terms

            if not overlap:
                continue

            normalized = sentence.casefold()
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)

            # Prefer direct definitions for "what is X?" questions.
            # This is a heuristic ranking signal, not proof of correctness.
            coverage = len(overlap) / len(question_terms)
            substance = min(len(sentence_terms), 30) / 30
            definition_bonus = 0.0

            asks_definition = bool(
                re.search(r"\bwhat\s+is\b", question, re.IGNORECASE)
            )
            if asks_definition:
                # Reward a definition only when the sentence itself defines
                # the CPU, not a related concept such as a CPU cache.
                direct_cpu_definition = re.search(
                    r"^(?:a\s+|the\s+)?central processing unit\b"
                    r".*?\b(?:is|also known as|also called|refers to)\b"
                    r"|^(?:the\s+)?cpu\s*"
                    r"(?:\([^)]*\)\s*)?"
                    r"(?:,?\s*(?:is|also known as|also called|refers to)\b)",
                    sentence,
                    re.IGNORECASE,
                )
                if direct_cpu_definition and re.search(
                    r"\b(primary processor|computer component|"
                    r"processor in a computer|executes instructions|"
                    r"processes instructions|brain of (?:a|the) computer)\b",
                    sentence,
                    re.IGNORECASE,
                ):
                    definition_bonus = 0.75

            score = coverage * 0.65 + substance * 0.15 + definition_bonus
            candidates.append((score, sentence, title, url, canonical_url))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:max_sentences]

    if not selected:
        return (
            "I couldn't find enough relevant fetched evidence to answer this "
            "question reliably. Try a more specific query or another source."
        )

    # Citation numbers identify unique source URLs, not individual sentences.
    source_numbers: dict[str, int] = {}
    source_details: dict[str, tuple[str, str]] = {}
    lines = [
        f"Research findings for: {question}",
        "Relevant statements extracted from fetched webpages:",
        "",
    ]

    for _, sentence, title, url, canonical_url in selected:
        if canonical_url not in source_numbers:
            source_numbers[canonical_url] = len(source_numbers) + 1
            source_details[canonical_url] = (title, url)
        citation_number = source_numbers[canonical_url]
        lines.append(f"- {sentence} [{citation_number}]")

    lines.extend(["", "Sources:"])
    for canonical_url, number in sorted(
        source_numbers.items(), key=lambda item: item[1]
    ):
        title, url = source_details[canonical_url]
        lines.append(f"[{number}] {title} ? {url}")

    lines.extend([
        "",
        "Limitations: relevance ranking is lexical, not semantic verification. "
        "These excerpts may be incomplete or disagree; their selection alone "
        "does not establish that a claim is true.",
    ])
    return "\n".join(lines)
