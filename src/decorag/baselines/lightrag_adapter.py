"""LightRAG / GraphRAG benchmark adapter implementing BaseRAGPipeline for Kaggle GPU benchmarking.

Tracks entity-graph index wall-time and query latency so Table 2 can report exact
efficiency and conflict-preservation trade-offs vs. DECO-RAG.

Requires optional package (installed in Kaggle GPU notebook):
    pip install lightrag-hku
"""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any

from decorag.pipelines.base import BaseRAGPipeline
from decorag.schemas import EpistemicAction, PipelineResponse, QueryRequest, SourceDocument


class LightRAGBaselinePipeline(BaseRAGPipeline):
    """Graph-based RAG baseline (LightRAG entity/relation graph + hybrid retrieval)."""

    def __init__(
        self,
        working_dir: Path = Path("/tmp/decorag_lightrag"),
        ollama_model: str = "qwen2.5:7b",
        embed_model: str = "nomic-embed-text",
        ollama_host: str = "http://127.0.0.1:11434",
        query_mode: str = "hybrid",
    ) -> None:
        self.name = f"lightrag_{query_mode}"
        self._working_dir = working_dir
        self._ollama_model = ollama_model
        self._embed_model = embed_model
        self._ollama_host = ollama_host
        self._query_mode = query_mode
        self._rag: Any = None
        self.last_index_time_s: float = 0.0

    def _run_async(self, coro: Any) -> Any:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        # Running inside Jupyter/Kaggle event loop
        import nest_asyncio

        nest_asyncio.apply()
        return loop.run_until_complete(coro)

    def index_documents(self, documents: list[SourceDocument]) -> int:
        from lightrag import LightRAG
        from lightrag.llm.ollama import ollama_embed, ollama_model_complete
        from lightrag.utils import EmbeddingFunc

        if self._working_dir.exists():
            shutil.rmtree(self._working_dir)
        self._working_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        self._rag = LightRAG(
            working_dir=str(self._working_dir),
            llm_model_func=ollama_model_complete,
            llm_model_name=self._ollama_model,
            llm_model_kwargs={"host": self._ollama_host, "options": {"num_ctx": 8192}},
            embedding_func=EmbeddingFunc(
                embedding_dim=768,
                max_token_size=8192,
                func=lambda texts: ollama_embed(
                    texts,
                    embed_model=self._embed_model,
                    host=self._ollama_host,
                ),
            ),
        )
        if hasattr(self._rag, "initialize_storages"):
            self._run_async(self._rag.initialize_storages())

        texts = [f"[{doc.doc_id}] {doc.title}\n{doc.content}" for doc in documents]
        self._rag.insert(texts)
        self.last_index_time_s = time.perf_counter() - t0
        return len(documents)

    def query(self, request: QueryRequest) -> PipelineResponse:
        from lightrag import QueryParam

        if self._rag is None:
            raise RuntimeError("Call index_documents() before query().")

        t0 = time.perf_counter()
        answer = str(self._rag.query(request.query, param=QueryParam(mode=self._query_mode)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PipelineResponse(
            query_id=request.query_id,
            query=request.query,
            pipeline_name=self.name,
            action=EpistemicAction.ANSWER,
            answer=answer,
            retrieved=[],
            latency_ms=elapsed_ms,
        )
