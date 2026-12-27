"""Lossless Markdown table & heading parser with SHA-256 source checksum tracking."""

from __future__ import annotations

import hashlib
import json
import re

from decorag.schemas import EvidenceChunk, SourceDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
_FAQ_Q_PREFIX_RE = re.compile(r"^(?:q(?:uestion)?\s*[:.]\s*)", re.IGNORECASE)
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]\s+|\d+[.)]\s+)")


def _is_faq_question_line(line: str) -> bool:
    """Return True if a single prose line looks like an FAQ question."""
    s = line.strip()
    if not s or len(s) > 220 or s.startswith("#") or "|" in s:
        return False
    s = _LIST_PREFIX_RE.sub("", s).strip()
    # Strip symmetric Markdown bold/italic wrappers around the line
    for wrap in ("**", "__", "*"):
        if s.startswith(wrap) and s.endswith(wrap) and len(s) > 2 * len(wrap):
            s = s[len(wrap) : -len(wrap)].strip()
    if _FAQ_Q_PREFIX_RE.match(s):
        return True
    return s.endswith("?") and len(s.split()) >= 2


def compute_source_checksum(text: str) -> str:
    """Deterministic SHA-256 checksum over normalized document content."""
    normalized = "\n".join(line.rstrip() for line in text.strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def compute_document_checksum(doc: SourceDocument) -> str:
    """Deterministic SHA-256 checksum covering content AND governance metadata (status, authority, date, scope, ACL)."""
    payload = {
        "content": "\n".join(line.rstrip() for line in doc.content.strip().splitlines()),
        "title": doc.title.strip(),
        "status": doc.status.value,
        "authority": doc.authority.value,
        "effective_date": doc.effective_date.isoformat(),
        "version": doc.version,
        "scope": doc.scope.model_dump(mode="json"),
        "acl": doc.acl.model_dump(mode="json"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    stripped = stripped.removeprefix("|")
    stripped = stripped.removesuffix("|")
    return [cell.strip() for cell in stripped.split("|")]


def parse_document_structured(
    doc: SourceDocument,
    max_prose_chars: int = 600,
    *,
    keep_faq_qa_together: bool = False,
) -> list[EvidenceChunk]:
    """Parse Markdown into header-bound atomic table rows and section-aware prose chunks.

    Guarantees that table rows are never sliced mid-row and always retain their column headers
    plus section heading context. When `keep_faq_qa_together=True` (off by default), each FAQ
    question line is kept in the same chunk as its immediately following answer paragraph.
    """
    checksum = doc.source_checksum or compute_document_checksum(doc)
    lines = doc.content.strip().splitlines()
    chunks: list[EvidenceChunk] = []
    chunk_idx = 0
    current_heading = doc.title

    def _make_chunk(text: str, chunk_type: str, extra_meta: dict[str, object] | None = None) -> None:
        nonlocal chunk_idx
        clean = text.strip()
        if not clean:
            return
        meta = dict(doc.metadata)
        meta["section_heading"] = current_heading
        if extra_meta:
            meta.update(extra_meta)
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{doc.doc_id}::s::{chunk_idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                text=clean,
                chunk_index=chunk_idx,
                authority=doc.authority,
                status=doc.status,
                effective_date=doc.effective_date,
                version=doc.version,
                scope=doc.scope,
                acl=doc.acl,
                chunk_type=chunk_type,
                source_checksum=checksum,
                metadata=meta,
            )
        )
        chunk_idx += 1

    prose_buf: list[str] = []

    def _flush_prose() -> None:
        if not prose_buf:
            return
        paragraph = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if not paragraph:
            return
        # Split long prose cleanly on paragraph boundaries if needed
        if len(paragraph) <= max_prose_chars:
            prefix = f"[{current_heading}] " if current_heading and not paragraph.startswith("#") else ""
            _make_chunk(f"{prefix}{paragraph}", "prose")
        else:
            for part in paragraph.split("\n\n"):
                part = part.strip()
                if part:
                    _make_chunk(f"[{current_heading}] {part}", "prose")

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        heading_m = _HEADING_RE.match(line.strip())
        if heading_m:
            _flush_prose()
            current_heading = heading_m.group(2).strip()
            i += 1
            continue

        # Detect Markdown table: header line followed by separator line
        if (
            "|" in line
            and i + 1 < n
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            _flush_prose()
            headers = _split_table_row(line)
            i += 2
            table_rows_text: list[str] = []
            row_num = 0
            while i < n and "|" in lines[i] and lines[i].strip():
                cells = _split_table_row(lines[i])
                pairs = [
                    f"{headers[col_i]}: {cells[col_i]}"
                    for col_i in range(min(len(headers), len(cells)))
                    if headers[col_i]
                ]
                if pairs:
                    row_str = f"[{current_heading}] Table Record — " + " | ".join(pairs)
                    _make_chunk(
                        row_str,
                        "table_row",
                        extra_meta={"table_headers": headers, "row_index": row_num},
                    )
                    table_rows_text.append(" | ".join(pairs))
                    row_num += 1
                i += 1
            # Also store a compact table overview chunk for broad table queries
            if table_rows_text:
                overview = f"[{current_heading}] Table Columns: {', '.join(headers)} ({row_num} records)."
                _make_chunk(overview, "table_block", extra_meta={"row_count": row_num})
            continue

        if not line.strip():
            if (
                keep_faq_qa_together
                and len(prose_buf) == 1
                and _is_faq_question_line(prose_buf[0])
            ):
                nxt = i + 1
                while nxt < n and not lines[nxt].strip():
                    nxt += 1
                if (
                    nxt < n
                    and not _HEADING_RE.match(lines[nxt].strip())
                    and not ("|" in lines[nxt] and nxt + 1 < n and _TABLE_SEP_RE.match(lines[nxt + 1]))
                    and not _is_faq_question_line(lines[nxt])
                ):
                    i += 1
                    continue
            _flush_prose()
            i += 1
            continue

        if keep_faq_qa_together and prose_buf and _is_faq_question_line(line):
            _flush_prose()

        prose_buf.append(line)
        i += 1

    _flush_prose()
    return chunks


class ChecksumSyncTracker:
    """Tracks document checksums so edits auto-purge stale chunks and re-index only changed docs."""

    def __init__(self) -> None:
        self._doc_checksums: dict[str, str] = {}

    def diff(self, documents: list[SourceDocument]) -> tuple[list[SourceDocument], list[str]]:
        """Return (docs_to_reindex, stale_doc_ids_to_purge)."""
        incoming_ids: set[str] = set()
        to_reindex: list[SourceDocument] = []
        stale_ids: list[str] = []

        for doc in documents:
            incoming_ids.add(doc.doc_id)
            cs = doc.source_checksum or compute_document_checksum(doc)
            prev = self._doc_checksums.get(doc.doc_id)
            if prev != cs:
                if prev is not None:
                    stale_ids.append(doc.doc_id)
                to_reindex.append(doc)
                self._doc_checksums[doc.doc_id] = cs

        removed = [doc_id for doc_id in list(self._doc_checksums) if doc_id not in incoming_ids]
        for doc_id in removed:
            del self._doc_checksums[doc_id]
            stale_ids.append(doc_id)

        return to_reindex, stale_ids
