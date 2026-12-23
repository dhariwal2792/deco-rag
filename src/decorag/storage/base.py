"""Abstract storage interface supporting dense search, BM25 search, and pre-retrieval ACLs."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from decorag.schemas import EvidenceChunk, RetrievedEvidence


class BaseVectorStore(ABC):
    @abstractmethod
    def clear(self) -> None:
        """Remove all indexed chunks."""

    @abstractmethod
    def add_chunks(self, chunks: list[EvidenceChunk], embeddings: np.ndarray) -> None:
        """Index chunks with their dense embeddings."""

    @abstractmethod
    def dense_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        tenant_id: str | None = None,
        user_role: str | None = None,
        enforce_acl: bool = False,
    ) -> list[RetrievedEvidence]:
        """Return top_k chunks ranked by cosine similarity."""

    @abstractmethod
    def count(self) -> int:
        """Return number of indexed chunks."""
