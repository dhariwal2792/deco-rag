"""Real neural Cross-Encoder reranker and Cross-Encoder NLI contradiction detector.

Runs natively on Apple Silicon (MPS), CUDA, or CPU via sentence-transformers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?\n])\s+")


def _ensure_torch_jit_compat() -> None:
    """Compatibility shim for Python 3.14 / PyTorch builds without `torch.jit.script`."""
    try:
        import torch

        if hasattr(torch, "jit") and not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn, *args, **kwargs: fn  # type: ignore[attr-defined]
    except ImportError:
        pass


def _detect_device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class NeuralCrossEncoderReranker:
    """Neural cross-encoder relevance scorer (default: cross-encoder/ms-marco-MiniLM-L-6-v2)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.device = device or _detect_device()
        self._model = CrossEncoder(model_name, device=self.device)

    def score_logits(self, query: str, texts: list[str]) -> list[float]:
        """Return raw uncompressed cross-encoder logits for scale-invariant conformal calibration."""
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        raw_logits = self._model.predict(pairs, show_progress_bar=False)
        arr = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        return [float(v) for v in arr]

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Return sigmoid-normalized relevance scores in (0, 1) for each (query, text) pair."""
        return [_sigmoid(v) for v in self.score_logits(query, texts)]


class NeuralNLIRebuttalDetector:
    """Local NLI cross-encoder for detecting semantic/paraphrased inter-context contradictions.

    Supports compact models (`cross-encoder/nli-distilroberta-base`) as well as stronger
    multi-dataset NLI models (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`).
    Inspects `id2label` dynamically so the contradiction probability index is always exact.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-distilroberta-base",
        device: str | None = None,
        aggregation: str = "mean",
    ) -> None:
        _ensure_torch_jit_compat()
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.device = device or _detect_device()
        self.aggregation = aggregation
        self._model = CrossEncoder(model_name, device=self.device)
        self._contra_idx = self._find_contradiction_index()

    def _find_contradiction_index(self) -> int:
        id2label: dict[Any, str] = getattr(self._model.model.config, "id2label", {})
        for idx, label in id2label.items():
            if "contra" in str(label).lower():
                return int(idx)
        # Standard fallback for cross-encoder/nli-deberta-v3-small: 0=contradiction, 1=entailment, 2=neutral
        return 0

    def contradiction_probs(
        self,
        text_pairs: list[tuple[str, str]],
        *,
        aggregation: str | None = None,
    ) -> list[float]:
        """Return symmetric contradiction probability in [0, 1].

        `aggregation`:
        - `'min'`: `min(P(contra|A,B), P(contra|B,A))` (highest precision; rejects asymmetric NLI noise)
        - `'geom'`: `sqrt(P(contra|A,B) * P(contra|B,A))` (balanced precision/recall)
        - `'mean'`: `0.5 * (P(contra|A,B) + P(contra|B,A))` (default backwards-compatible blend)
        """
        if not text_pairs:
            return []
        agg = aggregation or self.aggregation
        # Evaluate both directions in a single batched forward pass for symmetry
        fwd_rev: list[tuple[str, str]] = []
        for a, b in text_pairs:
            fwd_rev.append((a[:512], b[:512]))
            fwd_rev.append((b[:512], a[:512]))

        logits = np.asarray(self._model.predict(fwd_rev, show_progress_bar=False), dtype=np.float64)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)
        # Numerically stable softmax
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        contra_col = probs[:, self._contra_idx]

        out: list[float] = []
        for i in range(len(text_pairs)):
            p_fwd = float(contra_col[2 * i])
            p_rev = float(contra_col[2 * i + 1])
            if agg == "min":
                out.append(min(p_fwd, p_rev))
            elif agg == "geom":
                out.append(math.sqrt(max(0.0, p_fwd * p_rev)))
            else:
                out.append(0.5 * (p_fwd + p_rev))
        return out


@dataclass
class AnswerSpanResult:
    """Extractive QA answerability result for a single (query, passage) pair."""

    margin: float
    span_logit: float
    null_logit: float
    answer_span: str
    answer_sentence: str


def _extract_containing_sentence(text: str, char_start: int, char_end: int, max_len: int = 420) -> str:
    """Return the sentence in `text` that spans `[char_start, char_end]`."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if char_start < 0 or char_end <= char_start or char_start >= len(text):
        return cleaned[:max_len]

    # Locate sentence boundaries around char_start
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_BOUNDARY_RE.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))

    for s_start, s_end in spans:
        if s_start <= char_start < s_end:
            sent = text[s_start:s_end].strip()
            if len(sent) >= 12:
                return sent[:max_len]
    # Fallback window around the answer span
    win_start = max(0, char_start - 160)
    win_end = min(len(text), char_end + 160)
    return text[win_start:win_end].strip()[:max_len]


class NeuralAnswerabilityScorer:
    """SQuAD-2.0 extractive QA answerability scorer (`s_ans = best_span_logit - null_logit`).

    Unlike passage-level relevance rerankers (which score topical distractors highly), a SQuAD-2.0
    extractive QA model explicitly contrasts the best non-empty answer span against the CLS
    no-answer logit, cleanly separating answer-bearing passages from hard topical distractors
    while also localizing the exact answer span and sentence for query-focused contradiction checks.
    """

    def __init__(
        self,
        model_name: str = "deepset/deberta-v3-large-squad2",
        device: str | None = None,
    ) -> None:
        _ensure_torch_jit_compat()
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.model_name = model_name
        self.device = device or _detect_device()
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._model = AutoModelForQuestionAnswering.from_pretrained(model_name, torch_dtype=dtype)
        self._model.to(self.device)
        self._model.eval()

    def score_pairs_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int = 32,
        max_length: int = 512,
        max_answer_tokens: int = 30,
        top_k: int = 20,
    ) -> list[AnswerSpanResult]:
        """Compute answerability margin and best answer span for each `(query, passage)` pair."""
        import torch

        if not pairs:
            return []

        results: list[AnswerSpanResult] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            queries = [q for q, _ in batch]
            contexts = [c if c.strip() else " " for _, c in batch]

            enc = self._tokenizer(
                queries,
                contexts,
                truncation="only_second",
                max_length=max_length,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping").tolist()
            model_inputs = {k: v.to(self.device) for k, v in enc.items()}

            with torch.no_grad():
                outputs = self._model(**model_inputs)
            start_logits_all = outputs.start_logits.detach().float().cpu().numpy()
            end_logits_all = outputs.end_logits.detach().float().cpu().numpy()

            for b_idx, (_, ctx_text) in enumerate(batch):
                s_logits = start_logits_all[b_idx]
                e_logits = end_logits_all[b_idx]
                seq_ids = enc.sequence_ids(b_idx)
                off_b = offsets[b_idx]

                null_score = float(s_logits[0] + e_logits[0])
                ctx_indices = [i for i, sid in enumerate(seq_ids) if sid == 1]
                if not ctx_indices:
                    results.append(
                        AnswerSpanResult(
                            margin=-20.0,
                            span_logit=-20.0,
                            null_logit=null_score,
                            answer_span="",
                            answer_sentence=ctx_text.strip()[:420],
                        )
                    )
                    continue

                ctx_start, ctx_end = ctx_indices[0], ctx_indices[-1]
                sub_s = s_logits[ctx_start : ctx_end + 1]
                sub_e = e_logits[ctx_start : ctx_end + 1]
                k_s = min(top_k, len(sub_s))
                k_e = min(top_k, len(sub_e))
                top_s = np.argpartition(sub_s, -k_s)[-k_s:]
                top_e = np.argpartition(sub_e, -k_e)[-k_e:]

                best_score = -1e9
                best_i = ctx_start
                best_j = ctx_start
                for si_rel in top_s:
                    si = int(ctx_start + si_rel)
                    s_val = float(s_logits[si])
                    for ei_rel in top_e:
                        ei = int(ctx_start + ei_rel)
                        if ei < si or (ei - si) > max_answer_tokens:
                            continue
                        cand = s_val + float(e_logits[ei])
                        if cand > best_score:
                            best_score = cand
                            best_i = si
                            best_j = ei

                if best_score <= -1e8:
                    best_i = int(ctx_start + int(np.argmax(sub_s)))
                    best_j = best_i
                    best_score = float(s_logits[best_i] + e_logits[best_j])

                char_start = int(off_b[best_i][0])
                char_end = int(off_b[best_j][1])
                span_txt = ctx_text[char_start:char_end].strip() if char_end > char_start else ""
                sent_txt = _extract_containing_sentence(ctx_text, char_start, char_end)
                results.append(
                    AnswerSpanResult(
                        margin=float(best_score - null_score),
                        span_logit=float(best_score),
                        null_logit=null_score,
                        answer_span=span_txt,
                        answer_sentence=sent_txt,
                    )
                )

        return results

    def score_passages(
        self,
        query: str,
        passages: list[str],
        *,
        batch_size: int = 32,
    ) -> list[AnswerSpanResult]:
        return self.score_pairs_batch([(query, p) for p in passages], batch_size=batch_size)


@dataclass
class QueryFocusedVerdict:
    """Structured verdict from Query-Focused Claim-Pair Verification."""

    verdict: str
    confidence: float
    llm_conflict_score: float
    extracted_answer_1: str
    extracted_answer_2: str


QF_VERIFY_SYSTEM_PROMPT = (
    "You are a factual consistency judge for a question-answering system. "
    "Given a Question and two short source excerpts, extract each source's factual answer "
    "to the Question and decide whether they CONTRADICT each other regarding the Question. "
    "Reply with ONLY a single JSON object and no extra text:\n"
    '{"a1": "<short answer from Source 1 or NONE>", '
    '"a2": "<short answer from Source 2 or NONE>", '
    '"verdict": "CONTRADICTS|COMPATIBLE|UNANSWERABLE", '
    '"confidence": 0.0}\n'
    "Rules:\n"
    "- CONTRADICTS: BOTH sources answer the Question, and their answers are mutually "
    "incompatible (different dates, numbers, names, places, entities, or yes vs no).\n"
    "- COMPATIBLE: Both sources give the same answer to the Question, or give complementary "
    "non-conflicting details (ignore unrelated background differences).\n"
    "- UNANSWERABLE: One or both sources do not answer the Question."
)


def parse_qf_llm_verdict(raw_text: str) -> tuple[str, float, str, str]:
    """Parse structured JSON (or fallback text) from a query-focused contradiction judge."""
    txt = (raw_text or "").strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            verdict = str(obj.get("verdict", "")).strip().upper()
            conf = float(obj.get("confidence", 0.75))
            conf = max(0.0, min(1.0, conf))
            a1 = str(obj.get("a1", "")).strip()
            a2 = str(obj.get("a2", "")).strip()
            if verdict in {"CONTRADICTS", "COMPATIBLE", "UNANSWERABLE"}:
                return verdict, conf, a1, a2
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    upper = txt.upper()
    if "CONTRADICT" in upper:
        return "CONTRADICTS", 0.75, "", ""
    if "UNANSWERABLE" in upper:
        return "UNANSWERABLE", 0.75, "", ""
    if "COMPATIBLE" in upper or "AGREE" in upper:
        return "COMPATIBLE", 0.75, "", ""
    return "COMPATIBLE", 0.50, "", ""


def llm_verdict_to_score(verdict: str, confidence: float) -> float:
    """Convert a 3-way verdict + confidence in [0, 1] into a continuous conflict intensity in [0, 1]."""
    conf = max(0.0, min(1.0, float(confidence)))
    v = verdict.strip().upper()
    if v == "CONTRADICTS":
        return float(0.50 + 0.50 * conf)
    if v == "COMPATIBLE":
        return float(0.50 * (1.0 - conf))
    if v == "UNANSWERABLE":
        return 0.05
    return 0.25


def verify_query_focused_pair_llm(
    query: str,
    passage_1: str,
    passage_2: str,
    span_1: str,
    span_2: str,
    sent_1: str,
    sent_2: str,
    llm: Any,
) -> QueryFocusedVerdict:
    """Run targeted query-focused 3-way contradiction verification using a local or API LLM."""
    excerpt_1 = sent_1 if sent_1 else passage_1[:420]
    excerpt_2 = sent_2 if sent_2 else passage_2[:420]
    user_prompt = (
        f"Question: {query}\n\n"
        f"Source 1 (candidate span: {span_1 or 'NONE'}):\n{excerpt_1}\n"
        f"Context 1 snippet: {passage_1[:500]}\n\n"
        f"Source 2 (candidate span: {span_2 or 'NONE'}):\n{excerpt_2}\n"
        f"Context 2 snippet: {passage_2[:500]}\n"
    )
    try:
        res = llm.generate(
            system_prompt=QF_VERIFY_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=110,
        )
        verdict, conf, a1, a2 = parse_qf_llm_verdict(res.text)
    except (OSError, RuntimeError, ValueError, KeyError, httpx.HTTPError):
        verdict, conf, a1, a2 = "COMPATIBLE", 0.50, span_1, span_2

    return QueryFocusedVerdict(
        verdict=verdict,
        confidence=conf,
        llm_conflict_score=llm_verdict_to_score(verdict, conf),
        extracted_answer_1=a1 or span_1,
        extracted_answer_2=a2 or span_2,
    )
