"""Real neural Cross-Encoder reranker and Cross-Encoder NLI contradiction detector.

Runs natively on Apple Silicon (MPS), CUDA, or CPU via sentence-transformers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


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
