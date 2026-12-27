"""Lightweight website loader for `decorag audit` using core `httpx` + stdlib HTMLParser.

Supports auditing a single webpage URL or crawling same-host policy/FAQ pages from a
website root with zero extra dependencies beyond a plain install.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

import httpx

from decorag.audit.audit_rules import extract_audit_metadata
from decorag.providers.llm import BaseLLM
from decorag.schemas import SourceDocument

_POLICY_URL_HINTS = (
    "return",
    "refund",
    "warranty",
    "shipping",
    "delivery",
    "faq",
    "help",
    "support",
    "policy",
    "policies",
    "terms",
    "privacy",
    "cancel",
    "exchange",
    "guarantee",
    "billing",
    "legal",
    "about",
)

_SKIP_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico",
    ".css", ".js", ".pdf", ".zip", ".tar", ".gz", ".mp4", ".mp3", ".woff", ".woff2",
)


_CHROME_ROLE_VALUES = frozenset(
    {"navigation", "menu", "menubar", "banner", "contentinfo", "complementary", "dialog", "status", "alert"}
)

_CHROME_ATTR_RE = re.compile(
    r"(?:^|[\s_-])(?:nav|navbar|navigation|menu|menubar|dropdown|breadcrumb|megamenu|mobile-menu|"
    r"site-header|site-footer|cart|minicart|mini-cart|cart-count|cart-badge|shopping-cart|bag-count|"
    r"cookie|consent|spinner|loader|loading|skeleton|announcement-bar)(?:$|[\s_-])",
    re.IGNORECASE,
)

_CART_COUNT_LINE_RE = re.compile(
    r"^(?:(?:my\s+|shopping\s+)?(?:cart|bag|basket)(?:\s*[:(\[]?\s*\d+\s*[)\]]?|\s+is\s+empty)?|"
    r"\d+\s+items?\s+in\s+(?:your\s+)?(?:cart|bag|basket)|"
    r"view\s+(?:cart|bag)\s*(?:\(\d+\))?)$",
    re.IGNORECASE,
)

_LOADING_LINE_RE = re.compile(
    r"^(?:loading(?:\s+[a-z0-9\s]{0,25})?(?:\.{1,3}|…)?|please\s+wait(?:\.{1,3}|…)?|fetching(?:\.{1,3}|…)?)$",
    re.IGNORECASE,
)


def _is_chrome_element(tag: str, attr_map: dict[str, str | None]) -> bool:
    if tag in _CleanHTMLParser._SKIP_TAGS:
        return True
    if (attr_map.get("aria-hidden") or "").strip().lower() == "true":
        return True
    role = (attr_map.get("role") or "").strip().lower()
    if role in _CHROME_ROLE_VALUES:
        return True
    id_cls = f"{attr_map.get('id') or ''} {attr_map.get('class') or ''}".strip()
    return bool(id_cls and _CHROME_ATTR_RE.search(id_cls))


class _CleanHTMLParser(HTMLParser):
    """Extract page title, main readable content (dropping chrome/menus/cart/loading), and hyperlinks."""

    _SKIP_TAGS = frozenset(
        {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "menu", "button", "dialog", "template"}
    )
    _BLOCK_TAGS = frozenset({"p", "div", "li", "tr", "br", "section", "article", "dt", "dd"})
    _CELL_TAGS = frozenset({"td", "th"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[bool] = []
        self._main_stack: list[bool] = []
        self._article_stack: list[bool] = []
        self._in_title = False
        self._heading_tag: str | None = None
        self._heading_buf: list[str] = []
        self.title_parts: list[str] = []
        self.h1_parts: list[str] = []
        self.chunks: list[str] = []
        self.main_chunks: list[str] = []
        self.article_chunks: list[str] = []
        self.links: list[str] = []

    @property
    def _skipping(self) -> bool:
        return any(self._skip_stack)

    def _append_chunk(self, text: str) -> None:
        self.chunks.append(text)
        if any(self._main_stack):
            self.main_chunks.append(text)
        if any(self._article_stack):
            self.article_chunks.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        if t == "a":
            href = (attr_map.get("href") or "").strip()
            if href:
                self.links.append(href)

        is_skip = _is_chrome_element(t, attr_map)
        self._skip_stack.append(is_skip)
        role = (attr_map.get("role") or "").strip().lower()
        self._main_stack.append(t == "main" or role == "main")
        self._article_stack.append(t == "article")

        if self._skipping:
            return
        if t == "title":
            self._in_title = True
        elif t in self._HEADING_TAGS:
            self._heading_tag = t
            self._heading_buf = []
        elif t in self._BLOCK_TAGS:
            self._append_chunk("\n")
        elif t in self._CELL_TAGS:
            self._append_chunk(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        was_skipping = self._skipping
        if self._skip_stack:
            self._skip_stack.pop()
        if not was_skipping:
            if t == "title":
                self._in_title = False
            elif t == self._heading_tag:
                heading_txt = " ".join("".join(self._heading_buf).split()).strip()
                if heading_txt and not _CART_COUNT_LINE_RE.match(heading_txt) and not _LOADING_LINE_RE.match(heading_txt):
                    prefix = "#" * int(t[1])
                    self._append_chunk(f"\n\n{prefix} {heading_txt}\n")
                    if t == "h1" and not self.h1_parts:
                        self.h1_parts.append(heading_txt)
                self._heading_tag = None
                self._heading_buf = []
            elif t in self._BLOCK_TAGS:
                self._append_chunk("\n")
            elif t in self._CELL_TAGS:
                self._append_chunk(" ")
        if self._main_stack:
            self._main_stack.pop()
        if self._article_stack:
            self._article_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._skipping:
            return
        if self._in_title:
            self.title_parts.append(data)
        elif self._heading_tag is not None:
            self._heading_buf.append(data)
        else:
            self._append_chunk(data)

    def extracted_title(self) -> str:
        t = " ".join("".join(self.h1_parts or self.title_parts).split()).strip()
        return t

    @staticmethod
    def _clean_lines(parts: list[str]) -> str:
        raw = "".join(parts)
        lines = [" ".join(ln.split()) for ln in raw.splitlines()]
        out: list[str] = []
        prev_blank = False
        for ln in lines:
            if not ln:
                if not prev_blank and out:
                    out.append("")
                prev_blank = True
                continue
            if _CART_COUNT_LINE_RE.match(ln) or _LOADING_LINE_RE.match(ln):
                continue
            out.append(ln)
            prev_blank = False
        return "\n".join(out).strip()

    def extracted_text(self) -> str:
        # Prefer explicit <main> / role="main" content, then <article>, then full body minus chrome
        main_txt = self._clean_lines(self.main_chunks)
        if len(main_txt) >= 40:
            return main_txt
        art_txt = self._clean_lines(self.article_chunks)
        if len(art_txt) >= 40:
            return art_txt
        return self._clean_lines(self.chunks)


def is_website_url(source: str) -> bool:
    """Return True if `source` looks like an HTTP(S) website address."""
    parsed = urlparse(source.strip())
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def _strip_www(host: str) -> str:
    return host.lower().strip().removeprefix("www.")


def _url_slug(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path.strip("/") or "home"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{parsed.netloc}_{path}").strip("_")
    return slug[:80]


def _link_priority(url: str) -> tuple[int, int, str]:
    low = url.lower()
    is_policy = 0 if any(h in low for h in _POLICY_URL_HINTS) else 1
    depth = urlparse(url).path.strip("/").count("/")
    return (is_policy, depth, url)


def _split_single_page_sections(
    url: str,
    title: str,
    text: str,
    *,
    mode: str,
    llm: BaseLLM | None,
) -> tuple[list[SourceDocument], list[dict[str, Any]]] | None:
    """If only one page is audited and it has >= 2 distinct H2/H3 sections, split into section docs."""
    parts = re.split(r"(?=^#{2,3}\s+)", text, flags=re.MULTILINE)
    sections = [p.strip() for p in parts if len(p.strip()) >= 60]
    if len(sections) < 2:
        return None
    docs: list[SourceDocument] = []
    log: list[dict[str, Any]] = []
    base_slug = _url_slug(url)
    for idx, sec in enumerate(sections, start=1):
        m = re.match(r"^#{2,3}\s+(.+)", sec)
        sec_title = m.group(1).strip() if m else f"{title} (Section {idx})"
        doc_id = f"{base_slug}_sec{idx}"
        meta, has_real_date = extract_audit_metadata(
            sec_title, sec, doc_id=doc_id, mode=mode, llm=llm
        )
        docs.append(
            SourceDocument(
                doc_id=doc_id,
                title=f"{sec_title} ({url})",
                content=meta.cleaned_content,
                authority=meta.authority,
                status=meta.status,
                effective_date=meta.effective_date,
                scope=meta.scope,
            )
        )
        log.append(
            {
                "doc_id": doc_id,
                "url": url,
                "title": sec_title,
                "status": meta.status.value,
                "authority": meta.authority.name,
                "effective_date": meta.effective_date.isoformat() if has_real_date else None,
                "has_real_date": has_real_date,
                "scope": meta.scope.model_dump(exclude_none=True),
                "confidence": meta.confidence,
                "warnings": meta.warnings,
            }
        )
    return docs, log


def load_website_url(
    url: str,
    *,
    max_pages: int = 20,
    mode: str = "fast",
    llm: BaseLLM | None = None,
    timeout: float = 15.0,
    client: httpx.Client | None = None,
    extract_metadata: bool = True,
) -> tuple[list[SourceDocument], list[dict[str, Any]]]:
    """Fetch a website URL and same-host linked pages into structured `SourceDocument`s."""
    start_url = urldefrag(url.strip())[0]
    root_host = urlparse(start_url).netloc.lower()
    allowed_canonical_hosts: set[str] = {_strip_www(root_host)}
    if not is_website_url(start_url):
        raise ValueError(f"Not a valid http(s) URL: {url}")

    own_client = client is None
    http_client = client or httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "deco-rag-audit/0.1 (+https://github.com/dhariwal2792/deco-rag)"},
    )

    visited: set[str] = set()
    queue: list[str] = [start_url]
    fetched_pages: list[tuple[str, str, str]] = []  # (final_url, title, text)
    first_error: str | None = None

    try:
        while queue and len(fetched_pages) < max(1, max_pages):
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)

            try:
                resp = http_client.get(current)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                if current == start_url:
                    first_error = str(exc)
                    break
                continue

            ctype = (resp.headers.get("content-type") or "").lower()
            if ctype and not any(t in ctype for t in ("text/html", "text/plain", "text/markdown", "application/xhtml")):
                continue

            final_url = urldefrag(str(resp.url))[0]
            visited.add(final_url)
            final_host = urlparse(final_url).netloc.lower()
            if current == start_url and final_host:
                allowed_canonical_hosts.add(_strip_www(final_host))

            if "text/plain" in ctype or "text/markdown" in ctype:
                text = resp.text.strip()
                title = urlparse(final_url).path.strip("/") or root_host
                links: list[str] = []
            else:
                parser = _CleanHTMLParser()
                parser.feed(resp.text)
                parser.close()
                text = parser.extracted_text()
                title = parser.extracted_title() or urlparse(final_url).path.strip("/") or root_host
                links = parser.links

            if len(text) >= 40:
                fetched_pages.append((final_url, title, text))

            if len(fetched_pages) < max_pages:
                discovered: list[str] = []
                for href in links:
                    if href.startswith(("mailto:", "tel:", "javascript:", "#")):
                        continue
                    nxt = urldefrag(urljoin(final_url, href))[0]
                    p_nxt = urlparse(nxt)
                    if p_nxt.scheme.lower() not in ("http", "https"):
                        continue
                    if _strip_www(p_nxt.netloc.lower()) not in allowed_canonical_hosts:
                        continue
                    if any(p_nxt.path.lower().endswith(ext) for ext in _SKIP_EXTENSIONS):
                        continue
                    if nxt not in visited and nxt not in queue:
                        discovered.append(nxt)
                discovered.sort(key=_link_priority)
                queue.extend(discovered)
                queue.sort(key=_link_priority)
    finally:
        if own_client:
            http_client.close()

    if not fetched_pages:
        detail = f" ({first_error})" if first_error else ""
        raise RuntimeError(f"Could not read any readable text pages from {start_url}{detail}")

    # Single-page URL fallback: split distinct H2/H3 sections so intra-page conflicts are still checked
    if len(fetched_pages) == 1 and extract_metadata:
        split_res = _split_single_page_sections(
            fetched_pages[0][0], fetched_pages[0][1], fetched_pages[0][2], mode=mode, llm=llm
        )
        if split_res is not None:
            return split_res

    docs: list[SourceDocument] = []
    extraction_log: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for page_url, title, text in fetched_pages:
        doc_id = _url_slug(page_url)
        if doc_id in seen_ids:
            idx = 2
            while f"{doc_id}_{idx}" in seen_ids:
                idx += 1
            doc_id = f"{doc_id}_{idx}"
        seen_ids.add(doc_id)

        if not extract_metadata:
            docs.append(
                SourceDocument(
                    doc_id=doc_id,
                    title=f"{title} ({page_url})",
                    content=text,
                )
            )
            extraction_log.append(
                {
                    "doc_id": doc_id,
                    "url": page_url,
                    "title": title,
                    "warnings": [],
                }
            )
            continue

        meta, has_real_date = extract_audit_metadata(
            title, text, doc_id=doc_id, mode=mode, llm=llm
        )
        docs.append(
            SourceDocument(
                doc_id=doc_id,
                title=f"{title} ({page_url})",
                content=meta.cleaned_content,
                authority=meta.authority,
                status=meta.status,
                effective_date=meta.effective_date,
                scope=meta.scope,
            )
        )
        extraction_log.append(
            {
                "doc_id": doc_id,
                "url": page_url,
                "title": title,
                "status": meta.status.value,
                "authority": meta.authority.name,
                "effective_date": meta.effective_date.isoformat() if has_real_date else None,
                "has_real_date": has_real_date,
                "scope": meta.scope.model_dump(exclude_none=True),
                "confidence": meta.confidence,
                "warnings": meta.warnings,
            }
        )

    return docs, extraction_log
