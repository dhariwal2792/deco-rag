"""Lightweight website loader for `decorag audit` using `httpx` + `BeautifulSoup`.

Supports auditing a single webpage URL or crawling same-host policy/FAQ pages from a
website root with a real HTML parser (handling void tags and unclosed tags cleanly).
"""

from __future__ import annotations

import re
import warnings
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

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

_NON_TEXT_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_CHROME_TAGS_OUTSIDE_MAIN = frozenset({"nav", "header", "footer", "aside", "menu", "dialog"})
_CHROME_TAGS_INSIDE_MAIN = frozenset({"nav", "header", "footer", "aside", "menu"})
_CHROME_ROLES_OUTSIDE_MAIN = frozenset(
    {"navigation", "menu", "menubar", "banner", "contentinfo", "complementary", "dialog"}
)
_CHROME_ROLES_INSIDE_MAIN = frozenset({"navigation", "menu", "menubar", "banner", "contentinfo", "complementary"})

# Whole-word class/id tokens representing page chrome (never matching dropdown/accordion/button/form)
_CHROME_CLASS_TOKENS = frozenset(
    {
        "nav",
        "navbar",
        "navigation",
        "menu",
        "menubar",
        "breadcrumb",
        "breadcrumbs",
        "megamenu",
        "mobile-menu",
        "site-header",
        "site-footer",
        "cart",
        "minicart",
        "mini-cart",
        "cart-count",
        "cart-badge",
        "shopping-cart",
        "bag-count",
        "cookie",
        "cookie-banner",
        "consent",
        "spinner",
        "loader",
        "loading",
        "skeleton",
        "announcement-bar",
    }
)

_PROTECTED_TAGS = frozenset({"html", "body", "main"})
_BLOCK_TAGS = frozenset(
    {"p", "div", "li", "tr", "br", "hr", "section", "article", "dt", "dd", "summary", "details", "blockquote"}
)
_CELL_TAGS = frozenset({"td", "th"})
_HEADING_TAGS = frozenset({"h1", "h2", "h3"})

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


def _has_chrome_class_or_id(tag: Tag) -> bool:
    """Match class names and id as exact whole tokens (never substrings)."""
    if tag.name in _PROTECTED_TAGS:
        return False
    classes = tag.get("class")
    if isinstance(classes, str):
        class_tokens = classes.split()
    elif isinstance(classes, list):
        class_tokens = [str(c).strip() for c in classes if str(c).strip()]
    else:
        class_tokens = []
    for tok in class_tokens:
        if tok.lower() in _CHROME_CLASS_TOKENS:
            return True
    tag_id = str(tag.get("id") or "").strip().lower()
    return tag_id in _CHROME_CLASS_TOKENS


def _should_drop_element(tag: Tag, *, inside_main: bool, root_tag: Tag) -> bool:
    if tag is root_tag or tag.name in _PROTECTED_TAGS:
        return False
    if tag.name in _NON_TEXT_TAGS:
        return True
    role = str(tag.get("role") or "").strip().lower()
    if inside_main:
        # Inside <main>, keep dropdowns, accordions, aria-hidden panels, buttons, and forms
        if tag.name in _CHROME_TAGS_INSIDE_MAIN or role in _CHROME_ROLES_INSIDE_MAIN:
            return True
        return _has_chrome_class_or_id(tag)
    if tag.name in _CHROME_TAGS_OUTSIDE_MAIN or role in _CHROME_ROLES_OUTSIDE_MAIN:
        return True
    if str(tag.get("aria-hidden") or "").strip().lower() == "true":
        return True
    return _has_chrome_class_or_id(tag)


def _render_soup_text(root: Tag, *, drop_cart_and_loading: bool = True) -> str:
    """Iteratively walk a BeautifulSoup subtree (no recursion) into clean text.

    Inserts a space when one element comes directly after another element with no text
    between them (fixing glued words like `<strong>SHIPPING COST</strong><span>From £4.99</span>`
    while keeping `<b>R</b>eturns` as `"Returns"`).
    """
    chunks: list[str] = []
    stack: list[tuple[str, Any]] = [("node", root)]

    while stack:
        kind, item = stack.pop()
        if kind == "text":
            chunks.append(str(item))
            continue

        node = item
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            chunks.append(str(node))
            continue
        if not isinstance(node, Tag):
            continue

        name = (node.name or "").lower()
        if name in _NON_TEXT_TAGS:
            continue
        if name in _HEADING_TAGS:
            heading_parts: list[str] = []
            h_stack: list[tuple[str, Any]] = [("node", node)]
            while h_stack:
                h_kind, h_cur = h_stack.pop()
                if h_kind == "text":
                    heading_parts.append(str(h_cur))
                    continue
                if isinstance(h_cur, Comment):
                    continue
                if isinstance(h_cur, NavigableString):
                    heading_parts.append(str(h_cur))
                    continue
                if isinstance(h_cur, Tag):
                    if (h_cur.name or "").lower() in _NON_TEXT_TAGS:
                        continue
                    h_children = [c for c in h_cur.children if not isinstance(c, Comment)]
                    for idx in range(len(h_children) - 1, -1, -1):
                        h_stack.append(("node", h_children[idx]))
                        if idx > 0 and isinstance(h_children[idx], Tag) and isinstance(h_children[idx - 1], Tag):
                            h_stack.append(("text", " "))
            heading_txt = " ".join("".join(heading_parts).split()).strip()
            if heading_txt and (
                not drop_cart_and_loading
                or (not _CART_COUNT_LINE_RE.match(heading_txt) and not _LOADING_LINE_RE.match(heading_txt))
            ):
                prefix = "#" * int(name[1])
                chunks.append(f"\n\n{prefix} {heading_txt}\n")
            continue
        if name == "br":
            chunks.append("\n")
            continue

        # LIFO stack: push closing separator, children in reverse order, then opening separator
        if name in _CELL_TAGS:
            stack.append(("text", " "))
        elif name in _BLOCK_TAGS:
            stack.append(("text", "\n"))

        children = [c for c in node.children if not isinstance(c, Comment)]
        for idx in range(len(children) - 1, -1, -1):
            stack.append(("node", children[idx]))
            if idx > 0 and isinstance(children[idx], Tag) and isinstance(children[idx - 1], Tag):
                stack.append(("text", " "))

        if name in _CELL_TAGS:
            stack.append(("text", " "))
        elif name in _BLOCK_TAGS:
            stack.append(("text", "\n"))

    raw = "".join(chunks)
    lines = [" ".join(ln.split()) for ln in raw.splitlines()]
    out: list[str] = []
    prev_blank = False
    for ln in lines:
        if not ln:
            if not prev_blank and out:
                out.append("")
            prev_blank = True
            continue
        if drop_cart_and_loading and (_CART_COUNT_LINE_RE.match(ln) or _LOADING_LINE_RE.match(ln)):
            continue
        out.append(ln)
        prev_blank = False
    return "\n".join(out).strip()


def _parse_html_page(html_text: str) -> tuple[str, str, list[str]]:
    """Parse HTML with BeautifulSoup, returning (title, cleaned_main_text, hyperlinks)."""
    soup = BeautifulSoup(html_text, "html.parser")

    # 1. Harvest all hyperlinks before cleaning chrome so nav/footer policy links are discovered
    links: list[str] = []
    for a in soup.find_all("a", href=True):
        href = str(a.get("href") or "").strip()
        if href:
            links.append(href)

    # 2. Extract page title (prefer <main> h1, then any h1, then <title>)
    title_tag = soup.find("title")
    doc_title = " ".join(title_tag.get_text(" ", strip=True).split()).strip() if title_tag else ""

    # Remove non-text tags globally first
    for bad in soup.find_all(list(_NON_TEXT_TAGS)):
        bad.decompose()

    # Capture full-page fallback text BEFORE stripping chrome
    body_or_root = soup.body if soup.body is not None else soup
    full_page_fallback = _render_soup_text(body_or_root, drop_cart_and_loading=True)
    if len(full_page_fallback) < 20:
        full_page_fallback = _render_soup_text(body_or_root, drop_cart_and_loading=False)

    # 3. Select main content root if present (prefer <main> / role="main", else <article>, else body)
    main_el = soup.find("main") or soup.find(attrs={"role": re.compile(r"^\s*main\s*$", re.IGNORECASE)})
    inside_main = main_el is not None
    if main_el is not None:
        root_tag: Tag = main_el
    else:
        article_el = soup.find("article")
        if article_el is not None and len(article_el.get_text(" ", strip=True)) >= 40:
            root_tag = article_el
            inside_main = True
        else:
            root_tag = body_or_root

    # Prefer H1 inside chosen root, else any H1, else <title>
    h1_tag = root_tag.find("h1") or soup.find("h1")
    h1_text = " ".join(h1_tag.get_text(" ", strip=True).split()).strip() if h1_tag else ""
    page_title = h1_text or doc_title

    # 4. Decompose chrome elements safely (never touching html, body, main, or chosen root)
    to_remove: list[Tag] = []
    for el in list(root_tag.find_all(True)):
        if _should_drop_element(el, inside_main=inside_main, root_tag=root_tag):
            to_remove.append(el)
    for el in to_remove:
        if el.parent is not None:
            el.decompose()

    cleaned_text = _render_soup_text(root_tag, drop_cart_and_loading=True)

    # 5. If little text is left after cleaning, fall back to the full page text
    if len(cleaned_text) < 40 and len(full_page_fallback) > len(cleaned_text):
        cleaned_text = full_page_fallback

    return page_title, cleaned_text, links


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
                try:
                    parsed_title, text, links = _parse_html_page(resp.text)
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(
                        f"Skipping page {final_url}: failed to parse HTML ({exc})",
                        UserWarning,
                        stacklevel=2,
                    )
                    if current == start_url:
                        first_error = f"failed to parse {final_url}: {exc}"
                    continue
                title = parsed_title or urlparse(final_url).path.strip("/") or root_host

            if text.strip():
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
