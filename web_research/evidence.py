"""Collect source-linked evidence from search results and public web pages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from web_research.page_fetcher import PageFetcher
from web_research.search_provider import DuckDuckGoSearchProvider


@dataclass(frozen=True)
class EvidenceRecord:
    """One search result and its separately recorded page-fetch outcome."""

    query: str
    search_title: str
    source_url: str
    search_snippet: str
    page_title: str = ""
    final_url: str = ""
    page_text: str = ""
    status_code: int | None = None
    content_type: str = ""
    fetch_error: str = ""

    @property
    def page_fetched(self) -> bool:
        return bool(self.page_text) and self.status_code == 200

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation of this evidence."""
        return asdict(self)


class EvidenceCollector:
    """Search the web and collect source-linked page text for local analysis.

    Search snippets are recorded separately from fetched page content.
    Neither is automatically considered true or treated as an instruction.
    """

    def __init__(
        self,
        search_provider: DuckDuckGoSearchProvider | None = None,
        page_fetcher: PageFetcher | None = None,
        max_pages: int = 3,
    ) -> None:
        if not 1 <= max_pages <= 8:
            raise ValueError("max_pages must be between 1 and 8")

        self.search_provider = search_provider or DuckDuckGoSearchProvider()
        self.page_fetcher = page_fetcher or PageFetcher()
        self.max_pages = max_pages

    def collect(self, query: str) -> list[EvidenceRecord]:
        """Search for a query and fetch a bounded number of result pages."""
        query = query.strip()
        if not query:
            return []

        results = self.search_provider.search(query)
        records: list[EvidenceRecord] = []

        for result in results[:self.max_pages]:
            base = {
                "query": query,
                "search_title": result.title,
                "source_url": result.url,
                "search_snippet": result.snippet,
            }

            try:
                page = self.page_fetcher.fetch(result.url)
                records.append(
                    EvidenceRecord(
                        **base,
                        page_title=page.title,
                        final_url=page.final_url,
                        page_text=page.text,
                        status_code=page.status_code,
                        content_type=page.content_type,
                    )
                )
            except Exception as exc:
                # Keep the search result even if the page cannot be fetched.
                records.append(
                    EvidenceRecord(
                        **base,
                        fetch_error=f"{type(exc).__name__}: {exc}",
                    )
                )

        return records

def format_evidence_response(
    records: list[EvidenceRecord],
    max_excerpt_chars: int = 1200,
) -> str:
    """Format fetched evidence with numbered source citations."""
    if max_excerpt_chars < 100:
        raise ValueError("max_excerpt_chars must be at least 100")

    unique_records: list[EvidenceRecord] = []
    seen_urls: set[str] = set()

    for record in records:
        if not record.page_fetched:
            continue

        url = (record.final_url or record.source_url).strip()
        canonical_url = url.rstrip("/").lower()

        if not url or canonical_url in seen_urls:
            continue

        seen_urls.add(canonical_url)
        unique_records.append(record)

    if not unique_records:
        return ""

    lines = [
        "Web research evidence",
        "Source-linked excerpts; claims are not independently verified.",
        "",
    ]

    for index, record in enumerate(unique_records, start=1):
        title = (record.page_title or record.search_title or "Untitled page").strip()
        url = (record.final_url or record.source_url).strip()
        excerpt = " ".join(record.page_text.split())

        if len(excerpt) > max_excerpt_chars:
            excerpt = excerpt[:max_excerpt_chars].rsplit(" ", 1)[0] + "..."

        lines.extend([
            f"[{index}] {title}",
            f"Source: {url}",
            f"Evidence excerpt: {excerpt}",
            "",
        ])

    lines.append("Refer to each citation number and its source URL.")
    return "\n".join(lines).strip()

