"""Common RAG pipeline interface shared across v0, v1, v1.5 baselines, and v2 DECO-RAG."""

from __future__ import annotations

from abc import ABC, abstractmethod

from decorag.schemas import PipelineResponse, QueryRequest, SourceDocument


class BaseRAGPipeline(ABC):
    name: str

    @abstractmethod
    def index_documents(self, documents: list[SourceDocument]) -> int:
        """Ingest and index documents. Returns number of chunks indexed."""

    @abstractmethod
    def query(self, request: QueryRequest) -> PipelineResponse:
        """Execute end-to-end retrieval + reasoning + generation."""
