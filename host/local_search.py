"""
host/local_search.py — Privacy-First Local-Host-Only Web Search & Text Reader.

SECURITY & PRIVACY INVARIANT:
  This module runs STRICTLY on the user's Windows PC / WSL2 host bridge.
  It is NEVER uploaded to or executed on the Google Colab GPU VM.

Capabilities:
  - Keyless DuckDuckGo HTML search (`https://html.duckduckgo.com/html/`).
  - Lightweight sanitized text-only webpage reader that strips `<script>`,
    `<style>`, `<iframe>`, `<noscript>`, `<svg>`, forms, images, ads/nav
    boilerplate, cookies, and tracking URL parameters (`utm_*`, `fbclid`, etc.).
  - Enforces a strict 10-second timeout and character cap so only compact,
    sanitized plain-text snippets ever travel over the encrypted SSH tunnel.
"""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

TRACKING_QUERY_PREFIXES = ("utm_", "mc_", "yclid", "gclid", "fbclid", "msclkid", "ref", "si")
STRIP_TAGS = {"script", "style", "iframe", "noscript", "svg", "canvas", "form", "nav", "footer", "aside"}


def strip_tracking_params(url: str) -> str:
    """Remove common ad/analytics tracking parameters from a URL."""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except Exception:
        return url.strip()
    if parsed.scheme not in ("http", "https"):
        return url.strip()
    params = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    clean_params = [
        (k, v)
        for k, v in params
        if not any(k.lower().startswith(pref) for pref in TRACKING_QUERY_PREFIXES)
    ]
    new_query = urllib.parse.urlencode(clean_params)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, ""))


def unwrap_ddg_redirect(href: str) -> str:
    """Extract the real destination URL from DuckDuckGo's `/l/?uddg=...` redirect wrapper."""
    raw = href.strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urllib.parse.urlsplit(raw)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        target = qs.get("uddg", [None])[0]
        if target:
            return strip_tracking_params(urllib.parse.unquote(target))
    return strip_tracking_params(raw)


class _TextSanitizerParser(HTMLParser):
    """HTML parser that extracts clean readable plain text while dropping active/noisy tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_chunks: list[str] = []
        self.text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        if low in STRIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if low == "title":
            self._in_title = True
        elif low in ("p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "article", "section"):
            self.text_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in STRIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if low == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title_chunks.append(text)
        else:
            self.text_chunks.append(text + " ")


def sanitize_html_to_text(raw_html: str, max_chars: int = 4000) -> dict[str, str]:
    """Strip scripts, styles, iframes, forms, images, and boilerplate into compact plain text."""
    # Pre-remove HTML comments
    cleaned = re.sub(r"<!--.*?-->", " ", raw_html, flags=re.DOTALL)
    parser = _TextSanitizerParser()
    parser.feed(cleaned)
    parser.close()

    title = re.sub(r"\s+", " ", " ".join(parser.title_chunks)).strip()
    raw_text = "".join(parser.text_chunks)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw_text.splitlines()]
    non_empty = [ln for ln in lines if ln]
    joined = "\n".join(non_empty)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rstrip() + "…"
    return {"title": title, "text": joined}


def parse_ddg_html_results(raw_html: str, max_results: int = 5) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML endpoint results into structured `{title, url, excerpt}` items."""
    results: list[dict[str, str]] = []
    # Match result links (`result__a`) and nearby snippets (`result__snippet`)
    blocks = re.split(r'<div[^>]+class="[^"]*result\b[^"]*"', raw_html)
    for block in blocks[1:]:
        link_match = re.search(
            r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            block,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if not link_match:
            continue
        href = unwrap_ddg_redirect(html.unescape(link_match.group(1)))
        if not href.startswith(("http://", "https://")):
            continue
        title = re.sub(r"<[^>]+>", "", html.unescape(link_match.group(2)))
        title = re.sub(r"\s+", " ", title).strip()

        snip_match = re.search(
            r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|'
            r'<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
            block,
            flags=re.DOTALL | re.IGNORECASE,
        )
        excerpt = ""
        if snip_match:
            raw_snip = snip_match.group(1) or snip_match.group(2) or ""
            excerpt = re.sub(r"<[^>]+>", "", html.unescape(raw_snip))
            excerpt = re.sub(r"\s+", " ", excerpt).strip()

        results.append({"title": title, "url": href, "excerpt": excerpt})
        if len(results) >= max_results:
            break
    return results


def _fetch_url_text(
    url: str,
    timeout: int = 10,
    post_data: bytes | None = None,
    max_bytes: int = 512_000,
) -> str:
    """Stateless HTTP fetch with zero cookies, strict timeout, and byte limit."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
        "Accept-Language": "en-US,en;q=0.9",
        "DNT": "1",
    }
    if post_data is not None:
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(url, data=post_data, headers=headers)
    # Build opener without HTTPCookieProcessor to guarantee zero cookies
    opener = urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if not any(t in ctype for t in ("text/", "html", "xml", "json", "")) and ctype:
            raise ValueError(f"Unsupported non-text content type: {ctype}")
        raw = resp.read(max_bytes)
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def local_web_search(query: str, max_results: int = 5, timeout: int = 10) -> dict[str, Any]:
    """Perform keyless DuckDuckGo HTML search locally and return clean snippets only."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Empty search query.", "results": []}
    post_body = urllib.parse.urlencode({"q": q, "kl": "us-en"}).encode("utf-8")
    try:
        raw_html = _fetch_url_text(
            "https://html.duckduckgo.com/html/",
            timeout=timeout,
            post_data=post_body,
        )
        items = parse_ddg_html_results(raw_html, max_results=max_results)
        return {
            "ok": True,
            "query": q,
            "source": "local_host_ddg",
            "results": items,
        }
    except Exception as exc:
        return {
            "ok": False,
            "query": q,
            "source": "local_host_ddg",
            "error": f"Local web search failed: {exc}",
            "results": [],
        }


def local_read_webpage_text(url: str, max_chars: int = 4000, timeout: int = 10) -> dict[str, Any]:
    """Fetch a webpage locally and return sanitized plain text only (zero JS/cookies/images)."""
    clean_url = strip_tracking_params(url)
    parsed = urllib.parse.urlsplit(clean_url)
    if parsed.scheme not in ("http", "https"):
        return {"ok": False, "url": clean_url, "error": "Only http/https URLs are permitted."}
    # Prevent reading local host / private loopback endpoints via SSRF
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.startswith("169.254."):
        return {"ok": False, "url": clean_url, "error": "Loopback/link-local URLs are blocked."}
    try:
        raw_html = _fetch_url_text(clean_url, timeout=timeout)
        extracted = sanitize_html_to_text(raw_html, max_chars=max_chars)
        return {
            "ok": True,
            "url": clean_url,
            "source": "local_host_reader",
            "title": extracted["title"],
            "excerpt": extracted["text"],
        }
    except Exception as exc:
        return {
            "ok": False,
            "url": clean_url,
            "source": "local_host_reader",
            "error": f"Local webpage read failed: {exc}",
        }
