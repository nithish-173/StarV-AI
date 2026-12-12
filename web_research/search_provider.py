"""DuckDuckGo HTML search provider for local Personal-AI research."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import parse_qs, quote, unquote, urlparse
import re

import httpx


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str = ""


class _SearchHTMLParser(HTMLParser):
    """Extract search-result links and snippets from DuckDuckGo HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[SearchResult] = []
        self._current_title: list[str] | None = None
        self._current_url = ""
        self._current_snippet = ""
        self._current_snippet_parts: list[str] | None = None
        self._capture_snippet = False

    @staticmethod
    def _clean(parts: list[str]) -> str:
        return re.sub(r"\s+", " ", " ".join(parts)).strip()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()

        if tag == "a" and "result__a" in classes:
            raw_url = attributes.get("href") or ""
            parsed = urlparse(raw_url)

            if parsed.scheme in ("http", "https") and parsed.netloc:
                target = raw_url
            elif parsed.netloc.endswith("duckduckgo.com") and parsed.path == "/l/":
                target = parse_qs(parsed.query).get("uddg", [""])[0]
            else:
                target = ""

            target = unquote(target).strip()
            target_parsed = urlparse(target)

            if target_parsed.scheme in ("http", "https") and target_parsed.hostname:
                self._current_url = target
                self._current_title = []
            else:
                self._current_url = ""
                self._current_title = None

        if tag in ("a", "div", "span") and "result__snippet" in classes:
            self._capture_snippet = True
            self._current_snippet_parts = []

    def handle_data(self, data: str) -> None:
        if self._current_title is not None:
            self._current_title.append(data)
        if self._capture_snippet and self._current_snippet_parts is not None:
            self._current_snippet_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._current_title is not None:
            title = self._clean(self._current_title)
            if title and self._current_url:
                self.results.append(
                    SearchResult(
                        title=title,
                        url=self._current_url,
                        snippet=self._current_snippet,
                    )
                )
            self._current_title = None
            self._current_url = ""

        if tag in ("a", "div", "span") and self._capture_snippet:
            snippet = self._clean(self._current_snippet_parts or [])
            if snippet:
                self._current_snippet = snippet
            self._capture_snippet = False
            self._current_snippet_parts = None


class DuckDuckGoSearchProvider:
    """Perform HTML search without an external AI API or search SDK."""

    SEARCH_URL = "https://html.duckduckgo.com/html/"

    def __init__(self, timeout: float = 10.0, max_results: int = 8) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        self.timeout = timeout
        self.max_results = max_results

    def search(self, query: str) -> list[SearchResult]:
        query = query.strip()
        if not query:
            return []

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
            )
        }

        unique: list[SearchResult] = []
        seen: set[str] = set()

        def _append_result(title: str, url: str, snippet: str = "") -> None:
            clean_url = str(url or "").strip()
            clean_title = str(title or "").strip()
            if not clean_url or not clean_title:
                return
            normalized = clean_url.rstrip("/")
            if normalized in seen:
                return
            seen.add(normalized)
            unique.append(
                SearchResult(
                    title=clean_title,
                    url=clean_url,
                    snippet=re.sub(r"<[^>]+>", "", str(snippet or "")).strip(),
                )
            )

        try:
            with httpx.Client(
                timeout=self.timeout,
                follow_redirects=False,
                headers=headers,
            ) as client:
                response = client.post(self.SEARCH_URL, data={"q": query})
                response.raise_for_status()

            parser = _SearchHTMLParser()
            parser.feed(response.text)

            for result in parser.results:
                _append_result(result.title, result.url, result.snippet)
                if len(unique) >= self.max_results:
                    return unique
        except Exception:
            # Continue cleanly into public JSON API fallbacks when HTML search is unavailable/blocked.
            pass

        # Fallback to non-CAPTCHA public Wikipedia & DuckDuckGo Instant Answer APIs
        # when HTML endpoints return an anti-bot challenge page (e.g. HTTP 202).
        if not unique:
            api_headers = {
                "User-Agent": "StarVResearchBot/1.0 (https://github.com/starv; educational)"
            }
            has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in query)
            wiki_hosts = ["ta.wikipedia.org", "en.wikipedia.org"] if has_tamil else ["en.wikipedia.org"]
            with httpx.Client(timeout=self.timeout, follow_redirects=True, headers=api_headers) as api_client:
                try:
                    ddg_resp = api_client.get(
                        "https://api.duckduckgo.com/",
                        params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
                    )
                    if ddg_resp.status_code == 200:
                        ddg_data = ddg_resp.json()
                        abs_url = str(ddg_data.get("AbstractURL") or "").strip()
                        abs_txt = str(ddg_data.get("AbstractText") or "").strip()
                        heading = str(ddg_data.get("Heading") or query).strip()
                        if abs_url and abs_txt:
                            _append_result(heading, abs_url, abs_txt)
                except Exception:
                    pass

                for host in wiki_hosts:
                    if len(unique) >= self.max_results:
                        break
                    try:
                        wiki_resp = api_client.get(
                            f"https://{host}/w/api.php",
                            params={
                                "action": "query",
                                "list": "search",
                                "srsearch": query,
                                "srlimit": min(5, self.max_results),
                                "format": "json",
                                "utf8": "1",
                            },
                        )
                        if wiki_resp.status_code == 200:
                            items = wiki_resp.json().get("query", {}).get("search", [])
                            for item in items:
                                title = str(item.get("title") or "").strip()
                                if not title:
                                    continue
                                wiki_url = f"https://{host}/wiki/{quote(title.replace(' ', '_'))}"
                                _append_result(title, wiki_url, item.get("snippet", ""))
                                if len(unique) >= self.max_results:
                                    break
                    except Exception:
                        pass

        return unique
