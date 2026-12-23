"""Deterministic in-memory vector & BM25 store for rapid reproducible experiments and CI."""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from decorag.schemas import EvidenceChunk, RetrievedEvidence
from decorag.storage.base import BaseVectorStore

_LEX_RE = re.compile(r"[a-z0-9_.-]+")


def _tokenize_lexical(text: str) -> list[str]:
    return _LEX_RE.findall(text.lower())


class MemoryVectorStore(BaseVectorStore):
    def __init__(self) -> None:
        self._chunks: list[EvidenceChunk] = []
        self._embeddings: np.ndarray | None = None
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    def clear(self) -> None:
        self._chunks = []
        self._embeddings = None
        self._bm25 = None
        self._tokenized_corpus = []

    def count(self) -> int:
        return len(self._chunks)

    def all_chunks(self) -> list[EvidenceChunk]:
        return list(self._chunks)

    def delete_by_doc_ids(self, doc_ids: set[str]) -> int:
        """Remove all chunks belonging to the given doc_ids and rebuild lexical index."""
        if not doc_ids or not self._chunks:
            return 0
        keep_indices = [i for i, ch in enumerate(self._chunks) if ch.doc_id not in doc_ids]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0
        self._chunks = [self._chunks[i] for i in keep_indices]
        self._tokenized_corpus = [self._tokenized_corpus[i] for i in keep_indices]
        if self._embeddings is not None:
            self._embeddings = self._embeddings[keep_indices] if keep_indices else None
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None
        return removed

    def document_frequencies(self) -> tuple[dict[str, int], int]:
        """Return (token -> chunk document frequency, total chunks) for OOV-aware IDF."""
        df: dict[str, int] = {}
        for tokens in self._tokenized_corpus:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        return df, len(self._tokenized_corpus)

    def add_chunks(self, chunks: list[EvidenceChunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match embeddings rows.")
        self._chunks.extend(chunks)
        emb = np.asarray(embeddings, dtype=np.float32)
        if self._embeddings is None:
            self._embeddings = emb
        else:
            self._embeddings = np.vstack([self._embeddings, emb])
        self._tokenized_corpus.extend(_tokenize_lexical(c.text) for c in chunks)
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def _allowed_indices(
        self,
        tenant_id: str | None,
        user_role: str | None,
        enforce_acl: bool,
    ) -> list[int]:
        if not enforce_acl:
            return list(range(len(self._chunks)))
        indices: list[int] = []
        for idx, ch in enumerate(self._chunks):
            if tenant_id is not None and ch.acl.tenant_id != tenant_id:
                continue
            if user_role is not None and user_role not in ch.acl.allowed_roles:
                continue
            indices.append(idx)
        return indices

    def dense_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        tenant_id: str | None = None,
        user_role: str | None = None,
        enforce_acl: bool = False,
    ) -> list[RetrievedEvidence]:
        if self._embeddings is None or not self._chunks:
            return []
        allowed = self._allowed_indices(tenant_id, user_role, enforce_acl)
        if not allowed:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm
        sub_emb = self._embeddings[allowed]
        sims = sub_emb @ q
        order = np.argsort(-sims)[:top_k]
        results: list[RetrievedEvidence] = []
        for rank, local_idx in enumerate(order, start=1):
            global_idx = allowed[int(local_idx)]
            score = float(sims[int(local_idx)])
            results.append(
                RetrievedEvidence(
                    chunk=self._chunks[global_idx],
                    score=score,
                    dense_score=score,
                    rank=rank,
                )
            )
        return results

    def bm25_search(
        self,
        query: str,
        top_k: int = 10,
        tenant_id: str | None = None,
        user_role: str | None = None,
        enforce_acl: bool = False,
    ) -> list[RetrievedEvidence]:
        if self._bm25 is None or not self._chunks:
            return []
        allowed = self._allowed_indices(tenant_id, user_role, enforce_acl)
        if not allowed:
            return []
        tokens = _tokenize_lexical(query)
        raw_scores = self._bm25.get_scores(tokens)
        scored = [(idx, float(raw_scores[idx])) for idx in allowed]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        results: list[RetrievedEvidence] = []
        for rank, (global_idx, score) in enumerate(scored[:top_k], start=1):
            results.append(
                RetrievedEvidence(
                    chunk=self._chunks[global_idx],
                    score=score,
                    bm25_score=score,
                    rank=rank,
                )
            )
        return results
