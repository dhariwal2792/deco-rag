"""Query-Adaptive Lexical-Dense Fusion (Q-RRF), lightweight reranking, and IDF clause coverage."""

from __future__ import annotations

import math
import re

from decorag.schemas import DocumentStatus, EvidenceChunk, RetrievedEvidence

# Exact technical identifiers: SKUs (SKU-402B), error codes (ERR_504_DB), versions (v3.12), policy IDs (SEC-104)
_EXACT_ID_RE = re.compile(
    r"\b(?:[A-Z]{2,}[-_][A-Z0-9_-]+|v\d+\.\d+(?:\.\d+)?|401\(k\))\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9_.-]+")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
        "from", "get", "has", "have", "how", "if", "in", "into", "is", "it", "its",
        "many", "may", "must", "not", "of", "on", "only", "or", "our", "per", "should",
        "that", "the", "their", "they", "this", "to", "under", "what", "when", "which",
        "who", "with", "within", "currently", "apply", "applied", "need", "required",
        "fast", "often", "long", "much", "happen", "happens", "after", "before", "acme", "corp", "customer", "customers", "company", "policy", "document",
    }
)

_STATUS_PRIOR = {
    DocumentStatus.ACTIVE: 1.0,
    DocumentStatus.DRAFT: 0.85,
    DocumentStatus.DEPRECATED: 0.70,
}


def extract_exact_identifiers(text: str) -> list[str]:
    """Extract technical identifiers (SKUs, error codes, firmware versions, policy codes)."""
    raw = _EXACT_ID_RE.findall(text)
    cleaned: list[str] = []
    for tok in raw:
        # Avoid matching ordinary hyphenated adjectives like "part-time" or "email-only"
        # unless the token contains at least one digit or underscore or starts with v\d.
        if any(ch.isdigit() for ch in tok) or "_" in tok:
            cleaned.append(tok.lower())
    return sorted(set(cleaned))


def _light_stem(tok: str) -> str:
    """Lightweight plural/inflection normalizer for domain-general lexical overlap."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith("ees"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def extract_content_tokens(text: str) -> list[str]:
    """Extract informative normalized content tokens excluding stopwords."""
    tokens = _WORD_RE.findall(text.lower())
    out: list[str] = []
    for tok in tokens:
        t = tok.strip(".-")
        if len(t) <= 1 or t in _STOPWORDS:
            continue
        stemmed = _light_stem(t)
        if stemmed in _STOPWORDS:
            continue
        out.append(stemmed)
    return out


def compute_lexical_specificity(
    query: str,
    df: dict[str, int],
    num_chunks: int,
) -> float:
    """Compute Q-RRF dynamic lexical weight alpha(q) in [0.15, 0.85]."""
    content = extract_content_tokens(query)
    if not content:
        return 0.50

    exact_ids = extract_exact_identifiers(query)
    rho_id = min(1.0, len(exact_ids) / max(1.0, len(content) * 0.4))

    max_idf = math.log(1.0 + (num_chunks + 1.0) / 0.5) if num_chunks > 0 else 1.0
    idfs = [
        math.log(1.0 + (num_chunks + 1.0) / (df.get(tok, 0) + 0.5)) / max(max_idf, 1e-6)
        for tok in content
    ]
    rho_idf = sum(idfs) / len(idfs)

    alpha = 0.18 + 0.60 * rho_id + 0.08 * rho_idf
    return max(0.15, min(0.85, alpha))


def fuse_rrf(
    dense_results: list[RetrievedEvidence],
    bm25_results: list[RetrievedEvidence],
    alpha: float = 0.50,
    k: int = 60,
    use_status_prior: bool = True,
    top_n: int = 20,
) -> list[RetrievedEvidence]:
    """Fuse dense and BM25 ranked lists via weighted Reciprocal Rank Fusion + optional status prior."""
    by_id: dict[str, RetrievedEvidence] = {}
    dense_ranks: dict[str, int] = {}
    bm25_ranks: dict[str, int] = {}
    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.chunk_id
        by_id[cid] = item
        dense_ranks[cid] = rank
        dense_scores[cid] = item.dense_score if item.dense_score is not None else item.score

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk.chunk_id
        if cid not in by_id:
            by_id[cid] = item
        bm25_ranks[cid] = rank
        bm25_scores[cid] = item.bm25_score if item.bm25_score is not None else item.score

    fused: list[RetrievedEvidence] = []
    fallback_rank = max(len(dense_results), len(bm25_results), 20) + 20

    for cid, item in by_id.items():
        r_bm25 = bm25_ranks.get(cid, fallback_rank)
        r_dense = dense_ranks.get(cid, fallback_rank)
        rrf_score = alpha * (1.0 / (k + r_bm25)) + (1.0 - alpha) * (1.0 / (k + r_dense))
        if use_status_prior:
            rrf_score *= _STATUS_PRIOR.get(item.chunk.status, 1.0)
        fused.append(
            RetrievedEvidence(
                chunk=item.chunk,
                score=rrf_score,
                dense_score=dense_scores.get(cid),
                bm25_score=bm25_scores.get(cid),
                rank=0,
            )
        )

    fused.sort(key=lambda x: x.score, reverse=True)
    for idx, item in enumerate(fused[:top_n], start=1):
        item.rank = idx
    return fused[:top_n]


def rerank_candidates(
    query: str,
    candidates: list[RetrievedEvidence],
    df: dict[str, int],
    num_chunks: int,
    top_k: int = 10,
    neural_reranker: object | None = None,
    use_rank_fusion: bool = False,
    rank_fusion_ce_weight: float = 0.35,
    rank_fusion_k: int = 60,
) -> list[RetrievedEvidence]:
    """Hybrid lexical-semantic reranker with optional neural Cross-Encoder scoring.

    When `neural_reranker` (providing `.score_pairs(query, texts)`) is supplied:
      - If `use_rank_fusion=False` (default, enterprise policy mode): blends cross-encoder
        score with exact-identifier precision and IDF coverage.
      - If `use_rank_fusion=True` (out-of-domain BEIR mode): applies rank-fused RRF
        interpolation `(1 - w) * 1/(k + r_qrrf) + w * 1/(k + r_ce)` (default `w=0.35, k=60`)
        matching `beir_bench.py` so out-of-domain MS-MARCO logits never erase strong
        bi-encoder ordering.
    """
    if not candidates:
        return []

    q_tokens = extract_content_tokens(query)
    q_ids = extract_exact_identifiers(query)
    max_idf = math.log(1.0 + (num_chunks + 1.0) / 0.5) if num_chunks > 0 else 1.0

    def _idf(tok: str) -> float:
        return math.log(1.0 + (num_chunks + 1.0) / (df.get(tok, 0) + 0.5)) / max(max_idf, 1e-6)

    q_weights = {t: _idf(t) for t in set(q_tokens)}
    total_w = sum(q_weights.values()) or 1.0
    max_rrf = max(c.score for c in candidates) or 1.0

    neural_scores: list[float] | None = None
    if neural_reranker is not None:
        neural_scores = neural_reranker.score_pairs(
            query,
            [f"{c.chunk.title}: {c.chunk.text[:600]}" for c in candidates],
        )

    if neural_scores is not None and use_rank_fusion:
        # Rank-fused interpolation matching beir_bench.py: (1 - w) * Q-RRF rank + w * CE rank
        ce_order = sorted(range(len(candidates)), key=lambda i: float(neural_scores[i]), reverse=True)
        ce_rank_map = {orig_i: r for r, orig_i in enumerate(ce_order, start=1)}
        w_ce = float(rank_fusion_ce_weight)
        k_rf = int(rank_fusion_k)
        rf_items: list[RetrievedEvidence] = []
        for idx_c, item in enumerate(candidates):
            r_qrrf = idx_c + 1
            r_ce = ce_rank_map[idx_c]
            rf_score = (1.0 - w_ce) * (1.0 / (k_rf + r_qrrf)) + w_ce * (1.0 / (k_rf + r_ce))
            rf_items.append(
                RetrievedEvidence(
                    chunk=item.chunk,
                    score=float(rf_score),
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                    rerank_score=float(neural_scores[idx_c]),
                    rank=0,
                )
            )
        rf_items.sort(key=lambda x: x.score, reverse=True)
        for idx, item in enumerate(rf_items[:top_k], start=1):
            item.rank = idx
        return rf_items[:top_k]

    reranked: list[RetrievedEvidence] = []
    for idx_c, item in enumerate(candidates):
        text_lower = f"{item.chunk.title} {item.chunk.text}".lower()
        c_tokens = set(extract_content_tokens(text_lower))

        # IDF-weighted token recall on this chunk
        matched_w = sum(w for t, w in q_weights.items() if t in c_tokens or t in text_lower)
        idf_cov = matched_w / total_w

        # Exact identifier match bonus / mismatch penalty (crucial for SKU-402A vs SKU-402B)
        if q_ids:
            id_hits = sum(1 for qid in q_ids if re.search(rf"(?<![a-z0-9_.-]){re.escape(qid)}(?![a-z0-9_.-])", text_lower))
            id_ratio = id_hits / len(q_ids)
        else:
            id_ratio = 1.0

        dense_sim = max(0.0, item.dense_score or 0.0)
        norm_rrf = item.score / max_rrf

        if neural_scores is not None:
            n_score = float(neural_scores[idx_c])
            if q_ids:
                ce_score = 0.45 * n_score + 0.35 * id_ratio + 0.20 * idf_cov
                if id_ratio == 0.0:
                    ce_score *= 0.20
            else:
                ce_score = 0.65 * n_score + 0.20 * idf_cov + 0.15 * norm_rrf
        else:
            # Combined calibrated relevance score in [0, 1]
            if q_ids:
                ce_score = 0.45 * id_ratio + 0.30 * idf_cov + 0.15 * norm_rrf + 0.10 * dense_sim
                if id_ratio == 0.0:
                    ce_score *= 0.25  # Strongly penalize chunks missing the exact requested SKU/code
            else:
                ce_score = 0.50 * idf_cov + 0.30 * norm_rrf + 0.20 * dense_sim

        # Prefer atomic table rows over generic table overview chunks when both match
        if item.chunk.chunk_type == "table_block":
            ce_score *= 0.75

        reranked.append(
            RetrievedEvidence(
                chunk=item.chunk,
                score=float(ce_score),
                dense_score=item.dense_score,
                bm25_score=item.bm25_score,
                rerank_score=float(ce_score),
                rank=0,
            )
        )

    reranked.sort(key=lambda x: x.score, reverse=True)
    for idx, item in enumerate(reranked[:top_k], start=1):
        item.rank = idx
    return reranked[:top_k]


def compute_clause_coverage(
    query: str,
    frontier_chunks: list[EvidenceChunk],
    df: dict[str, int],
    num_chunks: int,
) -> float:
    """Compute OOV-aware IDF query-clause coverage in [0, 1] over surviving frontier F(q).

    Returns low coverage whenever the query contains exact technical identifiers or
    high-IDF/OOV entities that are absent from the surviving frontier.
    """
    if not frontier_chunks:
        return 0.0

    combined = "\n".join(f"{ch.title} {ch.text}" for ch in frontier_chunks).lower()
    frontier_tokens = set(extract_content_tokens(combined))

    # Hard identifier gate: if query asks for SKU-777Z / ERR_999_QUANTUM / v5.0 and it is absent
    q_ids = extract_exact_identifiers(query)
    if q_ids:
        id_present = [
            1.0
            if re.search(rf"(?<![a-z0-9_.-]){re.escape(qid)}(?![a-z0-9_.-])", combined)
            else 0.0
            for qid in q_ids
        ]
        if any(p == 0.0 for p in id_present):
            return 0.05 * (sum(id_present) / len(id_present))

    q_tokens = extract_content_tokens(query)
    if not q_tokens:
        return 0.0

    total_w = 0.0
    matched_w = 0.0
    oov_count = 0
    for tok in set(q_tokens):
        doc_freq = df.get(tok, 0)
        # Also check plural/raw variants in df when store indexed raw tokens
        if doc_freq == 0:
            doc_freq = max(df.get(tok + "s", 0), df.get(tok + "es", 0))
        # OOV tokens (doc_freq == 0) get elevated weight because an unseen named entity
        # (e.g., "japan", "fedramp", "brazil", "globex") signals an out-of-corpus query.
        w = math.log(1.0 + (num_chunks + 1.0) / (doc_freq + 0.5))
        if doc_freq == 0:
            w *= 2.5
            oov_count += 1
        total_w += w
        if tok in frontier_tokens or tok in combined:
            matched_w += w

    cov = matched_w / max(total_w, 1e-6)
    # Extra check: if multiple informative terms are completely OOV, dampen coverage
    if oov_count >= 2:
        cov *= 0.60
    return float(max(0.0, min(1.0, cov)))
