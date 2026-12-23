"""LlamaIndex benchmark adapter implementing BaseRAGPipeline for apples-to-apples comparison.

Requires optional packages (installed in Kaggle GPU notebook):
    pip install llama-index-core llama-index-embeddings-huggingface llama-index-llms-ollama
"""

from __future__ import annotations

import time
from typing import Any

from decorag.pipelines.base import BaseRAGPipeline
from decorag.schemas import (
    EpistemicAction,
    EvidenceChunk,
    PipelineResponse,
    QueryRequest,
    RetrievedEvidence,
    SourceDocument,
)


class LlamaIndexBaselinePipeline(BaseRAGPipeline):
    """Industry-standard LlamaIndex VectorStoreIndex RAG adapter."""

    def __init__(
        self,
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        ollama_model: str = "qwen2.5:7b",
        ollama_base_url: str = "http://127.0.0.1:11434",
        similarity_top_k: int = 5,
    ) -> None:
        self.name = "llamaindex_vector"
        self._embed_model_name = embed_model_name
        self._ollama_model = ollama_model
        self._ollama_base_url = ollama_base_url
        self._top_k = similarity_top_k
        self._index: Any = None
        self._query_engine: Any = None
        self.last_index_time_s: float = 0.0

    def index_documents(self, documents: list[SourceDocument]) -> int:
        from llama_index.core import Document, Settings, VectorStoreIndex
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.llms.ollama import Ollama

        t0 = time.perf_counter()
        Settings.embed_model = HuggingFaceEmbedding(model_name=self._embed_model_name)
        Settings.llm = Ollama(
            model=self._ollama_model,
            base_url=self._ollama_base_url,
            request_timeout=120.0,
            temperature=0.0,
        )

        li_docs = [
            Document(
                text=doc.content,
                doc_id=doc.doc_id,
                metadata={
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "status": doc.status.value,
                    "authority": int(doc.authority),
                    "tenant_id": doc.acl.tenant_id,
                },
            )
            for doc in documents
        ]
        self._index = VectorStoreIndex.from_documents(li_docs, show_progress=False)
        self._query_engine = self._index.as_query_engine(similarity_top_k=self._top_k)
        self.last_index_time_s = time.perf_counter() - t0
        return len(li_docs)

    def query(self, request: QueryRequest) -> PipelineResponse:
        if self._query_engine is None:
            raise RuntimeError("Call index_documents() before query().")
        t0 = time.perf_counter()
        resp = self._query_engine.query(request.query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        retrieved: list[RetrievedEvidence] = []
        for rank, node_with_score in enumerate(getattr(resp, "source_nodes", []), start=1):
            meta = dict(node_with_score.node.metadata or {})
            doc_id = str(meta.get("doc_id", "unknown"))
            chunk = EvidenceChunk(
                chunk_id=str(node_with_score.node.node_id),
                doc_id=doc_id,
                title=str(meta.get("title", doc_id)),
                text=str(node_with_score.node.get_content()),
                chunk_index=rank - 1,
            )
            retrieved.append(
                RetrievedEvidence(
                    chunk=chunk,
                    score=float(node_with_score.score or 0.0),
                    rank=rank,
                )
            )

        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=EpistemicAction.ANSWER,
            answer=str(resp),
            retrieved=retrieved,
            frontier_chunk_ids=[r.chunk.chunk_id for r in retrieved],
            latency_ms=elapsed_ms,
        )
