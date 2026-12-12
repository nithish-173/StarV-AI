"""Fetch public web pages and extract readable text for research."""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx


@dataclass(frozen=True)
class FetchedPage:
    url: str
    final_url: str
    title: str
    text: str
    status_code: int
    content_type: str


class _ReadableHTML(HTMLParser):
    """Extract page titles and text while skipping common non-content regions."""

    HIDDEN_TAGS = {
        "script", "style", "noscript", "svg", "nav", "footer",
        "header", "aside", "form", "button", "select", "option", "table", "thead", "tbody", "tfoot", "tr", "th", "td", "figure", "figcaption",
    }
    HIDDEN_ROLES = {
        "navigation", "banner", "contentinfo", "complementary",
    }
    HIDDEN_CLASS_PARTS = {
        "navigation", "navbar", "breadcrumb", "sidebar",
        "site-header", "site-footer", "cookie-banner",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self._title_depth = 0
        self._hidden_depth = 0
        self._tag_stack: list[tuple[str, bool]] = []

    @classmethod
    def _is_hidden(cls, tag: str, attrs) -> bool:
        attributes = dict(attrs)
        role = (attributes.get("role") or "").lower()
        classes = (attributes.get("class") or "").lower().replace("_", "-")
        element_id = (attributes.get("id") or "").lower().replace("_", "-")

        if tag in cls.HIDDEN_TAGS or role in cls.HIDDEN_ROLES:
            return True

        identifiers = f"{classes} {element_id}"
        return any(part in identifiers for part in cls.HIDDEN_CLASS_PARTS)

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        hidden = self._is_hidden(tag, attrs)
        self._tag_stack.append((tag, hidden))

        if tag == "title":
            self._title_depth += 1
        if hidden:
            self._hidden_depth += 1

        if not self._hidden_depth and tag in {
            "p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr",
        }:
            self.text_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if tag == "title" and self._title_depth:
            self._title_depth -= 1

        for index in range(len(self._tag_stack) - 1, -1, -1):
            stack_tag, was_hidden = self._tag_stack[index]
            if stack_tag == tag:
                removed = self._tag_stack[index:]
                del self._tag_stack[index:]
                self._hidden_depth -= sum(1 for _, hidden in removed if hidden)
                self._hidden_depth = max(0, self._hidden_depth)
                break

        if not self._hidden_depth and tag in {
            "p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr",
        }:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._title_depth:
            self.title_parts.append(data)
        if not self._hidden_depth:
            self.text_parts.append(data)


class PageFetcher:
    """Fetch a limited amount of HTML from publicly routable hosts."""

    def __init__(
        self,
        timeout: float = 12.0,
        max_bytes: int = 1_500_000,
        max_redirects: int = 5,
        max_text_chars: int = 30_000,
    ) -> None:
        if timeout <= 0 or max_bytes <= 0 or max_redirects < 0:
            raise ValueError("Invalid fetch limits")
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.max_text_chars = max_text_chars

    @staticmethod
    def _validate_public_url(url: str) -> None:
        parts = urlsplit(url)

        if parts.scheme.lower() not in {"http", "https"}:
            raise ValueError("Only HTTP and HTTPS URLs are allowed")
        if not parts.hostname or parts.username or parts.password:
            raise ValueError("Invalid URL or embedded credentials")
        if parts.port not in (None, 80, 443):
            raise ValueError("Non-standard ports are not allowed")

        host = parts.hostname
        if host.lower() == "localhost" or host.lower().endswith(".localhost"):
            raise ValueError("Local hosts are not allowed")

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            try:
                addresses = [
                    ipaddress.ip_address(item[4][0])
                    for item in socket.getaddrinfo(
                        host, parts.port or (443 if parts.scheme == "https" else 80),
                        type=socket.SOCK_STREAM
                    )
                ]
            except socket.gaierror as exc:
                raise ValueError(f"Could not resolve host: {host}") from exc

        if not addresses or any(not address.is_global for address in addresses):
            raise ValueError("Non-public IP addresses are not allowed")

    def fetch(self, url: str) -> FetchedPage:
        current_url = url

        headers = {
            "User-Agent": "StarV-Research/0.1 (public-page text extraction)",
            "Accept": "text/html,application/xhtml+xml",
        }

        with httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,
            headers=headers,
        ) as client:
            for redirect_count in range(self.max_redirects + 1):
                self._validate_public_url(current_url)

                with client.stream("GET", current_url) as response:
                    if response.status_code in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError("Redirect response has no Location header")
                        if redirect_count >= self.max_redirects:
                            raise ValueError("Too many redirects")
                        current_url = urljoin(str(response.url), location)
                        continue

                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()

                    if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
                        raise ValueError(f"Unsupported content type: {content_type or 'unknown'}")

                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > self.max_bytes:
                            raise ValueError("Page exceeds configured size limit")

                    encoding = response.encoding or "utf-8"
                    html = bytes(body).decode(encoding, errors="replace")
                    parser = _ReadableHTML()
                    parser.feed(html)

                    title = " ".join(" ".join(parser.title_parts).split())
                    text = "\n".join(part.strip() for part in "".join(parser.text_parts).splitlines() if part.strip())
                    text = text[:self.max_text_chars]

                    return FetchedPage(
                        url=url,
                        final_url=str(response.url),
                        title=title,
                        text=text,
                        status_code=response.status_code,
                        content_type=content_type,
                    )

        raise ValueError("Unable to fetch page")
