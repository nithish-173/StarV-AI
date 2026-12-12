from dataclasses import dataclass

import pytest

from web_research.evidence import EvidenceCollector
from web_research.page_fetcher import PageFetcher, _ReadableHTML
from web_research.search_provider import (
    DuckDuckGoSearchProvider,
    SearchResult,
)


def test_search_provider_returns_empty_for_blank_query():
    provider = DuckDuckGoSearchProvider()
    assert provider.search("   ") == []


def test_search_provider_rejects_invalid_limits():
    with pytest.raises(ValueError):
        DuckDuckGoSearchProvider(max_results=0)


def test_html_parser_extracts_title_and_readable_text():
    parser = _ReadableHTML()
    parser.feed(
        "<html><head><title>Example Title</title></head>"
        "<body><nav>Navigation</nav><main><p>Hello research.</p>"
        "<script>ignore_this()</script></main></body></html>"
    )

    title = " ".join(" ".join(parser.title_parts).split())
    text = " ".join(" ".join(parser.text_parts).split())

    assert title == "Example Title"
    assert "Hello research." in text
    assert "ignore_this" not in text
    assert "Navigation" not in text


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "http://127.0.0.1/",
        "http://localhost/",
        "http://192.168.1.1/",
        "http://[::1]/",
        "https://user:pass@example.com/",
        "https://example.com:8443/",
    ],
)
def test_fetcher_rejects_unsafe_or_unsupported_urls(url):
    with pytest.raises(ValueError):
        PageFetcher._validate_public_url(url)


@dataclass
class FakePage:
    url: str
    final_url: str
    title: str
    text: str
    status_code: int
    content_type: str


class FakeSearchProvider:
    def __init__(self, results):
        self.results = results
        self.received_query = None

    def search(self, query):
        self.received_query = query
        return self.results


class FakePageFetcher:
    def __init__(self, page=None, error=None):
        self.page = page
        self.error = error
        self.received_urls = []

    def fetch(self, url):
        self.received_urls.append(url)
        if self.error:
            raise self.error
        return self.page


def test_evidence_collector_keeps_source_and_page_text_separate():
    result = SearchResult(
        title="Official guide",
        url="https://docs.example.org/guide",
        snippet="Search snippet text",
    )
    page = FakePage(
        url=result.url,
        final_url="https://docs.example.org/guide/",
        title="Guide page",
        text="Fetched page content",
        status_code=200,
        content_type="text/html",
    )
    search = FakeSearchProvider([result])
    fetcher = FakePageFetcher(page=page)

    collector = EvidenceCollector(
        search_provider=search,
        page_fetcher=fetcher,
        max_pages=2,
    )
    records = collector.collect("example guide")

    assert search.received_query == "example guide"
    assert len(records) == 1
    record = records[0]
    assert record.page_fetched
    assert record.search_snippet == "Search snippet text"
    assert record.page_text == "Fetched page content"
    assert record.source_url == result.url
    assert record.final_url.endswith("/")
    assert record.to_dict()["query"] == "example guide"


def test_evidence_collector_preserves_search_result_when_fetch_fails():
    result = SearchResult(
        title="Unavailable page",
        url="https://docs.example.org/unavailable",
        snippet="Search result remains useful as a lead",
    )
    search = FakeSearchProvider([result])
    fetcher = FakePageFetcher(error=TimeoutError("simulated timeout"))

    collector = EvidenceCollector(
        search_provider=search,
        page_fetcher=fetcher,
        max_pages=1,
    )
    records = collector.collect("unavailable page")

    assert len(records) == 1
    assert not records[0].page_fetched
    assert records[0].search_title == "Unavailable page"
    assert records[0].search_snippet.startswith("Search result remains")
    assert "simulated timeout" in records[0].fetch_error


def test_evidence_collector_returns_empty_for_blank_query():
    search = FakeSearchProvider([])
    fetcher = FakePageFetcher()
    collector = EvidenceCollector(
        search_provider=search,
        page_fetcher=fetcher,
    )

    assert collector.collect("  ") == []
    assert search.received_query is None
    assert fetcher.received_urls == []


def test_unknown_thinking_pipeline_expands_typos_and_marks_researched(tmp_path):
    from learning.unknown_question_manager import UnknownQuestionManager
    from web_research.unknown_thinking_pipeline import UnknownQuestionThinkingPipeline

    queries = UnknownQuestionThinkingPipeline.think_queries("Create a Hello worldjava program for javaa")
    assert len(queries) >= 2
    assert any("world java" in q.lower() and "java" in q.lower() for q in queries)

    result = SearchResult(
        title="Photosynthesis Overview",
        url="https://en.wikipedia.org/wiki/Photosynthesis",
        snippet="Photosynthesis converts sunlight into chemical energy in plants.",
    )
    page = FakePage(
        url=result.url,
        final_url=result.url,
        title="Photosynthesis Overview",
        text=(
            "Photosynthesis converts light energy into chemical energy inside plant chloroplasts. "
            "Chlorophyll absorbs sunlight to combine water and carbon dioxide into glucose and oxygen."
        ),
        status_code=200,
        content_type="text/html",
    )
    collector = EvidenceCollector(
        search_provider=FakeSearchProvider([result]),
        page_fetcher=FakePageFetcher(page=page),
        max_pages=2,
    )
    uq = UnknownQuestionManager(queue_file=tmp_path / "uq.json")
    pipeline = UnknownQuestionThinkingPipeline(unknown_questions=uq)
    answer = pipeline.resolve("What is photosynthesis in plants?", collector=collector)

    assert answer is not None
    assert "chloroplasts" in answer.lower()
    assert "[1]" in answer
    item = uq.get_question("What is photosynthesis in plants?")
    assert item is not None
    assert item["status"] == "RESEARCHED"


def test_unknown_thinking_pipeline_uses_snippet_fallback_when_page_fetch_blocked(tmp_path):
    from learning.unknown_question_manager import UnknownQuestionManager
    from web_research.unknown_thinking_pipeline import UnknownQuestionThinkingPipeline

    result = SearchResult(
        title="Vertex AI Gemini",
        url="https://docs.example.org/vertex-gemini",
        snippet="Vertex AI provides managed endpoints, tuning, and grounding for Gemini multimodal models.",
    )
    collector = EvidenceCollector(
        search_provider=FakeSearchProvider([result]),
        page_fetcher=FakePageFetcher(error=TimeoutError("blocked")),
        max_pages=1,
    )
    uq = UnknownQuestionManager(queue_file=tmp_path / "uq_snippet.json")
    pipeline = UnknownQuestionThinkingPipeline(unknown_questions=uq)
    answer = pipeline.resolve("What is Gemini and Vertex AI?", collector=collector)

    assert answer is not None
    assert "Vertex AI provides managed endpoints" in answer
    assert "[1]" in answer
    assert uq.get_question("What is Gemini and Vertex AI?")["status"] == "RESEARCHED"


def test_unknown_thinking_pipeline_stores_knowledge_and_connects_graph(tmp_path):
    from knowledge.knowledge_graph import KnowledgeGraph
    from knowledge.knowledge_retriever import KnowledgeRetriever
    from learning.unknown_question_manager import UnknownQuestionManager
    from web_research.unknown_thinking_pipeline import UnknownQuestionThinkingPipeline

    kb_file = tmp_path / "knowledge.json"
    kb_file.write_text('{"Physics": {"description": "Study of matter and energy.", "examples": []}}', encoding="utf-8")
    kg_file = tmp_path / "knowledge_graph.json"
    kg_file.write_text('{"nodes": [], "relationships": []}', encoding="utf-8")

    kb = KnowledgeRetriever(knowledge_file=kb_file)
    kg = KnowledgeGraph(graph_file=kg_file)
    uq = UnknownQuestionManager(queue_file=tmp_path / "uq_connect.json")

    result = SearchResult(
        title="Penicillin - Wikipedia",
        url="https://en.wikipedia.org/wiki/Penicillin",
        snippet="Penicillin is a group of antibiotics originally discovered by Alexander Fleming in medicine.",
    )
    collector = EvidenceCollector(
        search_provider=FakeSearchProvider([result]),
        page_fetcher=FakePageFetcher(error=TimeoutError("blocked")),
        max_pages=1,
    )

    pipeline = UnknownQuestionThinkingPipeline(
        unknown_questions=uq,
        knowledge_retriever=kb,
        knowledge_graph=kg,
    )
    hypotheses = pipeline.build_hallucination_hypotheses(
        "Who discovered penicillin?",
        draft_hypothesis="Alexander Fleming medicine discovery",
    )
    assert len(hypotheses) >= 2

    answer = pipeline.resolve(
        "Who discovered penicillin?",
        collector=collector,
        draft_hypothesis="Alexander Fleming medicine discovery",
    )
    assert answer is not None
    assert "Alexander Fleming" in answer
    assert any(item["name"] == "Penicillin" for item in kb.search("Penicillin"))
    rels = kg.get_relationships("Penicillin")
    assert any(r["target"] == "Science & Medicine" for r in rels)
