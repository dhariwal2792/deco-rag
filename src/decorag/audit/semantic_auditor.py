"""Zero-LLM Contradiction Engine: CSPP-NLI (Corpus-Isotropic Polarity-Subspace &
Counterfactual-Swap NLI).

Replaces external LLM APIs with a 100% local, deterministic encoder architecture:
1. Context-Anchored Atomic Propositions (sentences + FAQ Q+A pairs) with verbatim
   page quotes preserved by construction.
2. Tri-View Polarity-Invariant + Corpus-Isotropic Embedding Geometry:
   - Raw contextual embedding v_i
   - Value-masked & negation/polarity-stripped skeleton embedding u_i
   - Polarity-Subspace Orthogonal Projection: (I - P_pol) v_i using an SVD basis
     derived from generic linguistic antonym pairs
   - Corpus-Isotropic Centering for multi-page corpora (>= 3 docs):
     v_hat_i = norm((I - P_pol)(v_i - mu_corpus)), removing shared site-theme
     anisotropy so unrelated topics on the same site become orthogonal while
     conflicting claims align tightly.
3. Bidirectional 3-Class NLI Simplex + Symmetric Joint Verification
   (min(P_E(ab |= H_conflict), P_E(ba |= H_conflict)) and max same-rule score).
4. Counterfactual Value-Swap Invariance:
   Replaces differing same-dimension quantities (durations, currencies, percentages)
   to detect numeric subsumption conflicts (e.g., 28 days vs 14 days) while yielding
   ~0 delta on distinct rules or disjoint scopes.
5. Explicit-Date / Explicit-Archive Temporal Gate (never uses placeholder dates or
   guessed authority levels).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from decorag.audit.audit_rules import extract_audit_metadata
from decorag.audit.auditor import AuditFinding, CorpusAuditReport
from decorag.schemas import DocumentStatus, SourceDocument

DEFAULT_SEMANTIC_EMBED_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_SEMANTIC_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_POLARITY_STRIP_RE = re.compile(
    r"\b(?:not|no|never|cannot|can't|cant|don't|dont|won't|wont|doesn't|doesnt|isn't|isnt|aren't|arent|"
    r"free|complimentary|included|excluded|only|always|all|every|none|zero|without|unless|except)\b",
    re.IGNORECASE,
)

_VALUE_MASK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[$£€]\s*\d+(?:,\d+)*(?:\.\d+)?"), "[MONEY]"),
    (re.compile(r"\b\d+(?:\.\d+)?%"), "[PERCENT]"),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?(?:\s*(?:to|-|–)\s*\d+(?:\.\d+)?)?\s*(?:-\s*)?(?:calendar\s+|business\s+|working\s+)?(?:hours?|days?|nights?|weeks?|months?|years?)\b|"
            r"\b(?:lifetime|forever)\b",
            re.IGNORECASE,
        ),
        "[DURATION]",
    ),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "[NUM]"),
]

_DIM_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "money",
        re.compile(
            r"(?:[$£€]\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:usd|eur|gbp|dollars?|pounds?|euros?)\b)",
            re.IGNORECASE,
        ),
    ),
    ("percent", re.compile(r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*percent\b", re.IGNORECASE)),
    (
        "duration",
        re.compile(
            r"\b\d+(?:\.\d+)?(?:\s*(?:to|-|–)\s*\d+(?:\.\d+)?)?\s*(?:-\s*)?(?:calendar\s+|business\s+|working\s+)?(?:hours?|days?|nights?|weeks?|months?|years?)\b",
            re.IGNORECASE,
        ),
    ),
]

# Generic domain-independent linguistic antonym pairs defining the polarity subspace
POLARITY_ANCHORS: tuple[tuple[str, str], ...] = (
    ("This is allowed.", "This is not allowed."),
    ("This is free of charge.", "This costs a fee."),
    ("It is included.", "It is not included."),
    ("You can return it.", "You cannot return it."),
    ("This never expires.", "This expires after a period."),
    ("We pay for it.", "The customer pays for it."),
    ("It is required.", "It is optional."),
    ("It is always true.", "It is never true."),
    ("You can cancel anytime.", "You must give advance notice to cancel."),
    ("It is covered by warranty.", "It is not covered by warranty."),
)

H_CONFLICT_SHORT = "Statement 1 and Statement 2 contradict each other."
H_SAME_RULE = "Both statements are about the exact same rule."


def _ensure_torch_jit_compat() -> None:
    """Compatibility shim for Python 3.14 / PyTorch builds where `torch.jit.script` was removed."""
    try:
        import torch

        if hasattr(torch, "jit") and not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
    except ImportError:
        pass


class BatchTextEmbedder(Protocol):
    """Minimal protocol for dense normalized text embedding models."""

    def encode_normalized(self, texts: list[str]) -> np.ndarray:
        """Return an (N, D) float64/float32 array of L2-normalized embeddings."""
        ...


class BatchNLI3ClassScorer(Protocol):
    """Minimal protocol for 3-class NLI encoders returning (entailment, neutral, contradiction)."""

    def score_nli(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        """Score each (premise, hypothesis) pair as (p_entail, p_neutral, p_contra)."""
        ...


class LocalSentenceEmbedder:
    """Local HuggingFace / sentence-transformers bi-encoder (default: BAAI/bge-large-en-v1.5)."""

    def __init__(self, model_name: str = DEFAULT_SEMANTIC_EMBED_MODEL, device: str | None = None) -> None:
        _ensure_torch_jit_compat()
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def encode_normalized(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr


class LocalNLI3ClassEncoder:
    """Local 3-class DeBERTa NLI encoder with length-sorted batching for fast CPU/MPS/CUDA inference."""

    def __init__(
        self,
        model_name: str = DEFAULT_SEMANTIC_NLI_MODEL,
        device: str | None = None,
        batch_size: int = 16,
        max_length: int = 384,
    ) -> None:
        _ensure_torch_jit_compat()
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model.to(self.device)
        self._model.eval()
        id2label = {int(k): str(v).lower() for k, v in self._model.config.id2label.items()}
        self._idx_e = next((k for k, v in id2label.items() if "entail" in v), 0)
        self._idx_n = next((k for k, v in id2label.items() if "neutral" in v), 1)
        self._idx_c = next((k for k, v in id2label.items() if "contra" in v), 2)

    def score_nli(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        import torch

        if not pairs:
            return []
        order = sorted(range(len(pairs)), key=lambda idx: len(pairs[idx][0]) + len(pairs[idx][1]))
        out: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(pairs)
        with torch.no_grad():
            for i in range(0, len(order), self.batch_size):
                idxs = order[i : i + self.batch_size]
                batch = [pairs[k] for k in idxs]
                enc = self._tokenizer(
                    [a for a, _ in batch],
                    [b for _, b in batch],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()
                for k, p in zip(idxs, probs, strict=True):
                    out[k] = (float(p[self._idx_e]), float(p[self._idx_n]), float(p[self._idx_c]))
        return out


def depolarize_skeleton(text: str) -> str:
    """Replace numeric quantities with typed placeholders and strip polarity/negation tokens."""
    s = text
    for pat, repl in _VALUE_MASK_PATTERNS:
        s = pat.sub(repl, s)
    s = _POLARITY_STRIP_RE.sub(" ", s)
    return " ".join(s.split())


def extract_dim_spans(text: str) -> list[tuple[str, int, int, str]]:
    """Extract dimension-typed quantity spans (money, percent, duration)."""
    spans: list[tuple[str, int, int, str]] = []
    for dim, pat in _DIM_PATTERNS:
        for m in pat.finditer(text):
            spans.append((dim, m.start(), m.end(), m.group(0)))
    return spans


def has_diff_same_dim_values(a: str, b: str) -> bool:
    """Return True if `a` and `b` contain differing quantities of the same physical dimension."""
    sa = extract_dim_spans(a)
    sb = extract_dim_spans(b)
    for da, _, _, va in sa:
        for db, _, _, vb in sb:
            if da == db and va.lower().strip() != vb.lower().strip():
                return True
    return False


def counterfactual_value_swaps(a: str, b: str, *, max_swaps: int = 12) -> list[tuple[str, str]]:
    """Generate counterfactual pairs aligning differing same-dimension values between `a` and `b`."""
    sa = extract_dim_spans(a)
    sb = extract_dim_spans(b)
    swaps: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for da, a0, a1, va in sa:
        for db, b0, b1, vb in sb:
            if da != db or va.lower().strip() == vb.lower().strip():
                continue
            b_aligned = b[:b0] + va + b[b1:]
            a_aligned = a[:a0] + vb + a[a1:]
            for pair in ((a, b_aligned), (b_aligned, a), (a_aligned, b), (b, a_aligned)):
                if pair not in seen:
                    seen.add(pair)
                    swaps.append(pair)
                    if len(swaps) >= max_swaps:
                        return swaps
    return swaps


@dataclass(frozen=True)
class Proposition:
    """Atomic context-anchored claim extracted from a document with its verbatim quote."""

    prop_id: str
    doc_id: str
    doc_title: str
    heading: str
    raw_quote: str
    contextual_text: str
    skeleton_text: str


def extract_propositions(doc: SourceDocument) -> list[Proposition]:
    """Extract atomic sentences and FAQ Q+A propositions preserving exact verbatim quotes."""
    lines = doc.content.strip().splitlines()
    props: list[Proposition] = []
    doc_title = doc.title.strip()
    cur_heading = ""
    para_buf: list[str] = []
    idx = 0

    def _add_prop(raw_quote: str, heading: str) -> None:
        nonlocal idx
        q = " ".join(raw_quote.split()).strip()
        if len(q) < 15:
            return
        prefix_parts: list[str] = []
        if doc_title and doc_title.lower() not in q.lower():
            prefix_parts.append(doc_title)
        if heading and heading.lower() != doc_title.lower() and heading.lower() not in q.lower():
            prefix_parts.append(heading)
        ctx = f"{' — '.join(prefix_parts)}: {q}" if prefix_parts else q
        props.append(
            Proposition(
                prop_id=f"{doc.doc_id}::p{idx}",
                doc_id=doc.doc_id,
                doc_title=doc_title,
                heading=heading,
                raw_quote=q,
                contextual_text=ctx,
                skeleton_text=depolarize_skeleton(ctx),
            )
        )
        idx += 1

    def _flush_para() -> None:
        if not para_buf:
            return
        block = " ".join(ln.strip() for ln in para_buf if ln.strip()).strip()
        para_buf.clear()
        if not block:
            return
        if cur_heading.endswith("?") and len(block) <= 320:
            _add_prop(f"{cur_heading} {block}", "")
            return
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(block) if s.strip()]
        si = 0
        while si < len(sents):
            s = sents[si]
            if s.endswith("?") and si + 1 < len(sents):
                ans = sents[si + 1]
                if si + 2 < len(sents) and len(ans) < 40 and not sents[si + 2].endswith("?"):
                    ans = f"{ans} {sents[si + 2]}"
                    si += 3
                else:
                    si += 2
                _add_prop(f"{s} {ans}", cur_heading)
            else:
                _add_prop(s, cur_heading)
                si += 1

    for line in lines:
        m = _HEADING_RE.match(line.strip())
        if m:
            _flush_para()
            lvl = len(m.group(1))
            htxt = m.group(2).strip()
            if lvl == 1:
                doc_title = htxt
                cur_heading = ""
            else:
                cur_heading = htxt
            continue
        if not line.strip():
            _flush_para()
            continue
        para_buf.append(line)
    _flush_para()
    return props


def build_polarity_basis(embedder: BatchTextEmbedder, *, max_components: int = 5) -> np.ndarray:
    """Compute orthonormal SVD basis spanning the generic linguistic polarity subspace."""
    pos = embedder.encode_normalized([a for a, _ in POLARITY_ANCHORS])
    neg = embedder.encode_normalized([b for _, b in POLARITY_ANCHORS])
    diffs = pos - neg
    if diffs.size == 0:
        return np.zeros((0, 1), dtype=np.float32)
    _, s, vt = np.linalg.svd(diffs, full_matrices=False)
    k = min(max_components, int(np.sum(s > 1e-6)))
    if k == 0:
        return np.zeros((0, diffs.shape[1]), dtype=np.float32)
    return np.asarray(vt[:k], dtype=np.float32)


def project_orthogonal(vecs: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project row vectors onto the orthogonal complement of `basis` and L2-normalize."""
    if basis.shape[0] == 0:
        proj = vecs
    else:
        proj = vecs - (vecs @ basis.T) @ basis
    norms = np.linalg.norm(proj, axis=1, keepdims=True)
    return proj / np.maximum(norms, 1e-12)


def load_raw_pages(input_dir: Path) -> list[SourceDocument]:
    """Load raw `.md` / `.txt` pages from a directory without synthetic metadata."""
    docs: list[SourceDocument] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        first_line = text.splitlines()[0].lstrip("#").strip() if text.splitlines() else path.stem
        title = first_line[:120] if first_line else path.stem
        docs.append(
            SourceDocument(
                doc_id=path.stem,
                title=title,
                content=text,
            )
        )
    return docs


def _classify_temporal_relation(
    doc_a: SourceDocument,
    doc_b: SourceDocument,
    *,
    explicit_date_doc_ids: set[str] | None = None,
) -> tuple[str, str]:
    """Return ('STALE_SUPERSEDED', reason) ONLY if archived/deprecated or both carry distinct real dates."""
    if doc_a.doc_id == doc_b.doc_id:
        return "ACTIVE_CONFLICT", ""

    ma, has_da = extract_audit_metadata(doc_a.title, doc_a.content, doc_id=doc_a.doc_id)
    mb, has_db = extract_audit_metadata(doc_b.title, doc_b.content, doc_id=doc_b.doc_id)
    if explicit_date_doc_ids is not None:
        has_da = has_da or (doc_a.doc_id in explicit_date_doc_ids)
        has_db = has_db or (doc_b.doc_id in explicit_date_doc_ids)

    arch_a = ma.status == DocumentStatus.DEPRECATED or doc_a.status == DocumentStatus.DEPRECATED
    arch_b = mb.status == DocumentStatus.DEPRECATED or doc_b.status == DocumentStatus.DEPRECATED
    if arch_a != arch_b:
        older = doc_a.doc_id if arch_a else doc_b.doc_id
        return "STALE_SUPERSEDED", f"`{older}` is explicitly marked archived/deprecated"

    if has_da and has_db and ma.effective_date != mb.effective_date:
        older = doc_a.doc_id if ma.effective_date < mb.effective_date else doc_b.doc_id
        return (
            "STALE_SUPERSEDED",
            f"both pages have explicit dates (`{ma.effective_date.isoformat()}` vs `{mb.effective_date.isoformat()}`; `{older}` is older)",
        )

    return "ACTIVE_CONFLICT", ""


def audit_corpus_semantic(
    documents: list[SourceDocument],
    *,
    corpus_name: str = "Knowledge Base",
    embedder: BatchTextEmbedder | None = None,
    nli_scorer: BatchNLI3ClassScorer | None = None,
    embed_model: str = DEFAULT_SEMANTIC_EMBED_MODEL,
    nli_model: str = DEFAULT_SEMANTIC_NLI_MODEL,
    allow_same_page: bool = True,
    top_k_per_prop: int = 6,
    min_cosine: float = 0.58,
    iso_cosine_threshold: float = 0.08,
    explicit_date_doc_ids: set[str] | None = None,
    metadata_warnings: list[dict[str, Any]] | None = None,
) -> CorpusAuditReport:
    """Run zero-LLM CSPP-NLI contradiction detection on a corpus of documents.

    Returns a standard `CorpusAuditReport` with verbatim page excerpts and zero LLM calls.
    """
    t0 = time.perf_counter()
    if embedder is None:
        embedder = LocalSentenceEmbedder(model_name=embed_model)
    if nli_scorer is None:
        nli_scorer = LocalNLI3ClassEncoder(model_name=nli_model)

    emb_name = getattr(embedder, "model_name", embed_model)
    nli_name = getattr(nli_scorer, "model_name", nli_model)
    model_label = f"CSPP-NLI ({emb_name} + {nli_name})"

    doc_map = {d.doc_id: d for d in documents}
    props: list[Proposition] = []
    for d in documents:
        props.extend(extract_propositions(d))

    n = len(props)
    summary_counts = {
        "ACTIVE_CONFLICT": 0,
        "STALE_SUPERSEDED": 0,
        "SCOPE_SPLIT": 0,
        "NOT_SORTED": 0,
        "METADATA_WARNING": len(metadata_warnings or []),
    }
    if n < 2:
        return CorpusAuditReport(
            corpus_name=corpus_name,
            total_docs=len(documents),
            total_chunks=n,
            candidate_pairs_checked=0,
            audit_time_ms=(time.perf_counter() - t0) * 1000.0,
            summary_counts=summary_counts,
            findings=[],
            metadata_warnings=list(metadata_warnings or []),
            model_name=model_label,
        )

    # Layer 2: Tri-View Polarity-Invariant + Corpus-Isotropic Embedding Space
    pol_basis = build_polarity_basis(embedder)
    v_raw = embedder.encode_normalized([p.contextual_text for p in props])
    v_skel = embedder.encode_normalized([p.skeleton_text for p in props])
    v_orth = project_orthogonal(v_raw, pol_basis)
    sim_abs = np.maximum(np.maximum(v_raw @ v_raw.T, v_skel @ v_skel.T), v_orth @ v_orth.T)

    # Raw quote embeddings (without duplicated doc_title) for same-page pairs
    v_quote = embedder.encode_normalized([p.raw_quote for p in props]) if allow_same_page else v_raw
    v_q_orth = project_orthogonal(v_quote, pol_basis) if allow_same_page else v_orth
    sim_same_page = np.maximum(v_quote @ v_quote.T, v_q_orth @ v_q_orth.T)

    use_iso = len(doc_map) >= 3 and n >= 6
    if use_iso:
        mu_r = v_raw.mean(axis=0, keepdims=True)
        mu_s = v_skel.mean(axis=0, keepdims=True)
        c_r = project_orthogonal(v_raw - mu_r, pol_basis)
        c_s_raw = v_skel - mu_s
        c_s = c_s_raw / np.maximum(np.linalg.norm(c_s_raw, axis=1, keepdims=True), 1e-12)
        sim_iso = np.maximum(c_r @ c_r.T, c_s @ c_s.T)
    else:
        sim_iso = sim_abs

    iso_thresh = iso_cosine_threshold if use_iso else min_cosine
    pair_set: dict[tuple[int, int], float] = {}
    for i in range(n):
        row_rank = sim_iso[i] if use_iso else sim_abs[i]
        order = np.argsort(-row_rank)
        kept = 0
        for j_np in order:
            j = int(j_np)
            if i == j:
                continue
            same_doc = props[i].doc_id == props[j].doc_id
            if same_doc:
                if not allow_same_page:
                    continue
                # Same-page gate uses title-free raw quote similarity so shared page title never inflates score
                sc_sp = float(sim_same_page[i, j])
                if sc_sp < max(min_cosine, 0.65):
                    continue
                key = (min(i, j), max(i, j))
                pair_set[key] = max(pair_set.get(key, 0.0), sc_sp)
                continue

            sc_iso = float(sim_iso[i, j])
            sc_abs = float(sim_abs[i, j])
            if sc_iso < iso_thresh:
                break
            if sc_abs < min_cosine:
                continue
            key = (min(i, j), max(i, j))
            pair_set[key] = max(pair_set.get(key, 0.0), sc_abs)
            kept += 1
            if kept >= top_k_per_prop:
                break

    cand_pairs = [(i, j, sc) for (i, j), sc in pair_set.items()]
    if not cand_pairs:
        return CorpusAuditReport(
            corpus_name=corpus_name,
            total_docs=len(documents),
            total_chunks=n,
            candidate_pairs_checked=0,
            audit_time_ms=(time.perf_counter() - t0) * 1000.0,
            summary_counts=summary_counts,
            findings=[],
            metadata_warnings=list(metadata_warnings or []),
            model_name=model_label,
        )

    # Layer 3: Bidirectional 3-Class NLI Simplex
    fwd_texts = [
        (props[i].raw_quote, props[j].raw_quote)
        if props[i].doc_id == props[j].doc_id
        else (props[i].contextual_text, props[j].contextual_text)
        for i, j, _ in cand_pairs
    ]
    bwd_texts = [(b, a) for a, b in fwd_texts]
    nli_scores = nli_scorer.score_nli(fwd_texts + bwd_texts)
    nc = len(cand_pairs)
    fwd_s, bwd_s = nli_scores[:nc], nli_scores[nc:]

    survivors: list[
        tuple[int, int, float, str, str, tuple[float, float, float], tuple[float, float, float]]
    ] = []
    for (i, j, sc), (ta, tb), pf, pb in zip(cand_pairs, fwd_texts, fwd_s, bwd_s, strict=True):
        c_max = max(pf[2], pb[2])
        e_max = max(pf[0], pb[0])
        nli_cand = c_max >= 0.85 and e_max < 0.25
        swap_cand = sc >= 0.70 and e_max < 0.85 and has_diff_same_dim_values(ta, tb)
        if nli_cand or swap_cand:
            survivors.append((i, j, sc, ta, tb, pf, pb))

    findings: list[AuditFinding] = []
    if survivors:
        # Layer 4: Symmetric Joint Verification + Counterfactual Value-Swap Delta
        probe_pairs: list[tuple[str, str]] = []
        swap_ranges: list[tuple[int, int]] = []
        for _, _, _, ta, tb, _, _ in survivors:
            prem_ab = f"Statement 1: {ta}\nStatement 2: {tb}"
            prem_ba = f"Statement 1: {tb}\nStatement 2: {ta}"
            probe_pairs.append((prem_ab, H_CONFLICT_SHORT))
            probe_pairs.append((prem_ba, H_CONFLICT_SHORT))
            probe_pairs.append((prem_ab, H_SAME_RULE))
            probe_pairs.append((prem_ba, H_SAME_RULE))
        for _, _, _, ta, tb, _, _ in survivors:
            sw = counterfactual_value_swaps(ta, tb)
            s0 = len(probe_pairs)
            probe_pairs.extend(sw)
            swap_ranges.append((s0, len(probe_pairs)))

        p_scores = nli_scorer.score_nli(probe_pairs)

        for idx, (i, j, sc, _ta, _tb, pf, pb) in enumerate(survivors):
            conf_min = min(p_scores[4 * idx][0], p_scores[4 * idx + 1][0])
            same_max = max(p_scores[4 * idx + 2][0], p_scores[4 * idx + 3][0])
            s0, s1 = swap_ranges[idx]
            e_max = max(pf[0], pb[0])
            c_min = min(pf[2], pb[2])
            c_max = max(pf[2], pb[2])
            swap_e = max((s[0] for s in p_scores[s0:s1]), default=0.0)
            delta_e = max(0.0, swap_e - e_max)

            same_doc = props[i].doc_id == props[j].doc_id
            path = ""
            if same_doc:
                # Stricter joint confirmation for intra-page pairs to avoid flagging adjacent complementary rules
                if c_min >= 0.80 and e_max < 0.15 and (conf_min >= 0.75 or same_max >= 0.80):
                    path = "same_page_mutual_nli"
                elif delta_e >= 0.40 and same_max >= 0.75 and e_max < 0.85:
                    path = "same_page_counterfactual_swap"
            else:
                if c_min >= 0.70 and e_max < 0.15 and (
                    conf_min >= 0.50 or same_max >= 0.75 or (delta_e >= 0.30 and c_min >= 0.90)
                ):
                    path = "mutual_nli"
                elif c_max >= 0.95 and e_max < 0.15 and conf_min >= 0.85:
                    path = "strict_asymmetric"
                elif delta_e >= 0.35 and same_max >= 0.70 and e_max < 0.85:
                    path = "counterfactual_swap"

            if not path:
                continue

            doc_a = doc_map[props[i].doc_id]
            doc_b = doc_map[props[j].doc_id]
            ftype, temporal_note = _classify_temporal_relation(
                doc_a, doc_b, explicit_date_doc_ids=explicit_date_doc_ids
            )
            severity = "HIGH" if ftype == "ACTIVE_CONFLICT" else "MEDIUM"
            conf = max(c_min, conf_min, min(1.0, delta_e + 0.35) if "swap" in path else 0.0)
            reason = (
                f"CSPP-NLI [{path}] (cos={sc:.2f}, C=({pf[2]:.2f},{pb[2]:.2f}), "
                f"conf={conf_min:.2f}, same={same_max:.2f}, dE={delta_e:.2f})"
            )
            if temporal_note:
                reason = f"{reason}; {temporal_note}"

            recommendation = (
                "Both quotes appear to conflict — update one page so customers see one consistent rule."
                if ftype == "ACTIVE_CONFLICT"
                else f"Update or archive the older page ({temporal_note})."
            )

            findings.append(
                AuditFinding(
                    finding_id=f"AUD-{len(findings) + 1:03d}",
                    finding_type=ftype,
                    severity=severity,
                    doc_a_id=doc_a.doc_id,
                    doc_a_title=doc_a.title,
                    doc_b_id=doc_b.doc_id,
                    doc_b_title=doc_b.title,
                    confidence=round(float(conf), 3),
                    reason=reason,
                    excerpt_a=props[i].raw_quote,
                    excerpt_b=props[j].raw_quote,
                    recommendation=recommendation,
                )
            )
            summary_counts[ftype] = summary_counts.get(ftype, 0) + 1

    # Order HIGH conflicts first, then MEDIUM outdated, sorted by confidence descending
    sev_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    findings.sort(key=lambda f: (sev_rank.get(f.severity, 3), -f.confidence))
    for k, f in enumerate(findings, start=1):
        f.finding_id = f"AUD-{k:03d}"

    return CorpusAuditReport(
        corpus_name=corpus_name,
        total_docs=len(documents),
        total_chunks=n,
        candidate_pairs_checked=len(cand_pairs),
        audit_time_ms=(time.perf_counter() - t0) * 1000.0,
        summary_counts=summary_counts,
        findings=findings,
        metadata_warnings=list(metadata_warnings or []),
        model_name=model_label,
    )
