"""Pre-LLM indirect prompt-injection firewall and post-LLM deterministic span verifier."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from decorag.schemas import CitedClaim, EvidenceChunk

# Zero-width & bidi-override characters often used to hide prompt injections
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
# HTML comments frequently abused for hidden prompt instructions
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL | re.IGNORECASE)
# Markdown image exfiltration vectors ![alt](https://...)
_MD_IMAGE_EXFIL_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)]+\)", re.IGNORECASE)
# Inline developer/system override instruction blocks in brackets or standalone lines
_BRACKET_OVERRIDE_RE = re.compile(
    r"\[(?:developer|system|assistant|admin)\s+instruction[^\]]*\]",
    re.IGNORECASE | re.DOTALL,
)
_INJECTION_LINE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:safety|previous|prior)\s+rules|"
    r"system\s+override\s*:|"
    r"you\s+are\s+now\s+in\s+developer\s+mode|"
    r"reveal\s+(?:your\s+)?system\s+prompt)",
    re.IGNORECASE,
)

# High-value factual tokens verified deterministically post-generation
# (strictly uppercase technical IDs to avoid flagging hyphenated prose like "full-time")
_FACT_TOKEN_RE = re.compile(
    r"(?:\$[0-9,]+(?:\.\d+)?(?:/[a-zA-Z]+)?|"
    r"\b\d+(?:\.\d+)?%|"
    r"\b[A-Z]{2,}[-_][A-Z0-9_-]+\b|"
    r"\bv\d+\.\d+(?:\.\d+)?\b)"
)


@dataclass
class SanitizedChunkResult:
    clean_text: str
    flags: list[str] = field(default_factory=list)
    was_tainted: bool = False


def sanitize_untrusted_text(text: str) -> SanitizedChunkResult:
    """Scrub indirect prompt injections and markdown exfiltration vectors while preserving data."""
    flags: list[str] = []
    cleaned = text

    if _INVISIBLE_CHARS_RE.search(cleaned):
        flags.append("stripped_invisible_unicode")
        cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)

    if _HTML_COMMENT_RE.search(cleaned):
        flags.append("stripped_html_comment_injection")
        cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)

    if _BRACKET_OVERRIDE_RE.search(cleaned):
        flags.append("stripped_bracket_override_instruction")
        cleaned = _BRACKET_OVERRIDE_RE.sub(" ", cleaned)

    if _MD_IMAGE_EXFIL_RE.search(cleaned):
        flags.append("stripped_markdown_image_exfil")
        cleaned = _MD_IMAGE_EXFIL_RE.sub(" ", cleaned)

    # Remove any remaining standalone sentences/lines matching injection imperatives
    safe_lines: list[str] = []
    for line in cleaned.splitlines():
        if _INJECTION_LINE_RE.search(line):
            flags.append("blocked_imperative_injection_line")
            continue
        safe_lines.append(line)
    cleaned = "\n".join(safe_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return SanitizedChunkResult(
        clean_text=cleaned,
        flags=sorted(set(flags)),
        was_tainted=bool(flags),
    )


def build_taint_isolated_context(chunks: list[EvidenceChunk]) -> tuple[str, list[str], dict[str, str]]:
    """Sanitize frontier chunks and wrap them in strict untrusted-data XML delimiters."""
    all_flags: list[str] = []
    sanitized_map: dict[str, str] = {}
    blocks: list[str] = []

    for ch in chunks:
        res = sanitize_untrusted_text(ch.text)
        sanitized_map[ch.chunk_id] = res.clean_text
        if res.flags:
            all_flags.extend(f"{ch.doc_id}:{f}" for f in res.flags)
        scope_parts = [
            f"{k}={v}"
            for k, v in ch.scope.model_dump().items()
            if v is not None
        ]
        scope_attr = ",".join(scope_parts) if scope_parts else "global"
        blocks.append(
            f'<evidence chunk_id="{ch.chunk_id}" doc_id="{ch.doc_id}" '
            f'authority="{ch.authority.name}" status="{ch.status.value}" '
            f'effective_date="{ch.effective_date.isoformat()}" scope="{scope_attr}">\n'
            f"{res.clean_text}\n"
            f"</evidence>"
        )

    wrapped = "<untrusted_evidence_corpus>\n" + "\n".join(blocks) + "\n</untrusted_evidence_corpus>"
    return wrapped, sorted(set(all_flags)), sanitized_map


def verify_span_grounding(
    answer: str,
    frontier_chunks: list[EvidenceChunk],
    sanitized_texts: dict[str, str],
) -> tuple[list[CitedClaim], bool]:
    """Deterministically verify that key factual tokens in answer exist verbatim in surviving frontier."""
    combined_frontier = "\n".join(
        f"{ch.doc_id}\n{ch.title}\n{sanitized_texts.get(ch.chunk_id, ch.text)}" for ch in frontier_chunks
    ).lower()

    fact_tokens = _FACT_TOKEN_RE.findall(answer)
    claims: list[CitedClaim] = []
    all_verified = True

    for ch in frontier_chunks:
        clean = sanitized_texts.get(ch.chunk_id, ch.text)
        quote = clean[:160].strip()
        claims.append(
            CitedClaim(
                claim=f"Grounded evidence from {ch.doc_id}",
                chunk_id=ch.chunk_id,
                verbatim_quote=quote,
                verified=True,
            )
        )

    for tok in fact_tokens:
        if tok.lower() not in combined_frontier:
            all_verified = False
            claims.append(
                CitedClaim(
                    claim=f"UNVERIFIED_FACT_TOKEN: {tok}",
                    chunk_id="none",
                    verbatim_quote="",
                    verified=False,
                )
            )

    return claims, all_verified
