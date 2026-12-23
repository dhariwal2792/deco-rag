"""Public BEIR Benchmark Runner (SciFact / NFCorpus) comparing Dense, BM25, Static RRF, and DECO-RAG Q-RRF + Rerank."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from decorag.eval.metrics import mrr_score, ndcg_at_k, recall_at_k
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.neural import NeuralCrossEncoderReranker
from decorag.retrieval.qrrf import compute_lexical_specificity
from decorag.storage.memory import _tokenize_lexical


def download_or_load_beir_dataset(
    dataset_name: str = "scifact",
    cache_dir: Path | None = None,
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Download a public BEIR dataset (`scifact` or `nfcorpus`) from HuggingFace and cache locally."""
    target_dir = cache_dir or Path(f"data/beir/{dataset_name}")
    cache_file = target_dir / f"{dataset_name}_cached.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return raw["corpus"], raw["queries"], raw["qrels"]

    from datasets import load_dataset

    target_dir.mkdir(parents=True, exist_ok=True)
    hf_corpus = f"BeIR/{dataset_name}"
    hf_qrels = f"BeIR/{dataset_name}-qrels"
    corpus_ds = load_dataset(hf_corpus, "corpus", split="corpus")
    queries_ds = load_dataset(hf_corpus, "queries", split="queries")
    qrels_ds = load_dataset(hf_qrels, split="test")

    corpus: dict[str, str] = {}
    for row in corpus_ds:
        doc_id = str(row["_id"])
        title = str(row.get("title", "") or "").strip()
        text = str(row.get("text", "") or "").strip()
        corpus[doc_id] = f"{title}\n{text}".strip() if title else text

    all_queries: dict[str, str] = {str(row["_id"]): str(row["text"]) for row in queries_ds}
    qrels: dict[str, dict[str, int]] = {}
    for row in qrels_ds:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = int(row["score"])
        if score > 0:
            qrels.setdefault(qid, {})[did] = score

    queries = {qid: all_queries[qid] for qid in qrels if qid in all_queries}
    cache_file.write_text(
        json.dumps({"corpus": corpus, "queries": queries, "qrels": qrels}),
        encoding="utf-8",
    )
    return corpus, queries, qrels


def download_or_load_beir_scifact(
    cache_dir: Path = Path("data/beir/scifact"),
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    return download_or_load_beir_dataset("scifact", cache_dir=cache_dir)


def _rrf_rank(
    dense_ids: list[str],
    bm25_ids: list[str],
    alpha: float,
    k: int = 60,
    top_n: int = 100,
) -> list[str]:
    scores: dict[str, float] = {}
    fallback = max(len(dense_ids), len(bm25_ids), 100) + 20
    d_rank = {d: r for r, d in enumerate(dense_ids, start=1)}
    b_rank = {d: r for r, d in enumerate(bm25_ids, start=1)}
    for did in set(d_rank) | set(b_rank):
        rd = d_rank.get(did, fallback)
        rb = b_rank.get(did, fallback)
        scores[did] = alpha * (1.0 / (k + rb)) + (1.0 - alpha) * (1.0 / (k + rd))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [d for d, _ in ranked[:top_n]]


def run_beir_benchmark(
    dataset_name: str = "scifact",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_pool: int = 50,
    max_queries: int | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full head-to-head retrieval ablation on a public BEIR dataset (`scifact` or `nfcorpus`)."""
    target_dir = cache_dir or Path(f"data/beir/{dataset_name}")
    corpus, queries, qrels = download_or_load_beir_dataset(dataset_name=dataset_name, cache_dir=target_dir)
    doc_ids = list(corpus.keys())
    doc_texts = [corpus[d] for d in doc_ids]

    qids = sorted(queries.keys())
    if max_queries is not None:
        qids = qids[:max_queries]

    # 1. Build BM25 index + corpus DF table
    tokenized_docs = [_tokenize_lexical(t) for t in doc_texts]
    bm25 = BM25Okapi(tokenized_docs)
    df: dict[str, int] = {}
    for toks in tokenized_docs:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    num_docs = len(doc_ids)

    # 2. Embed corpus + queries with real dense neural embedder (cached on disk for fast reruns)
    embedder = SentenceTransformersEmbedder(model_name=embedding_model)
    emb_cache = target_dir / f"corpus_emb_{embedding_model.replace('/', '_')}.npy"
    if emb_cache.exists():
        doc_embs = np.load(emb_cache)
    else:
        doc_embs = embedder.embed_texts(doc_texts)
        np.save(emb_cache, doc_embs)
    query_embs = embedder.embed_texts([queries[qid] for qid in qids])

    reranker = NeuralCrossEncoderReranker(model_name=reranker_model)

    methods = [
        "v0_dense_only",
        "bm25_only",
        "v1_static_rrf",
        "deco_qrrf_only",
        "v1_static_rrf_rerank",
        "deco_qrrf_rerank",
    ]
    per_method: dict[str, dict[str, list[float]]] = {
        m: {"ndcg10": [], "r10": [], "r20": [], "mrr": [], "fail20": [], "lat_ms": []}
        for m in methods
    }

    for q_idx, qid in enumerate(qids):
        q_text = queries[qid]
        rel_ids = list(qrels[qid].keys())

        # Dense retrieval
        t0 = time.perf_counter()
        sims = doc_embs @ query_embs[q_idx]
        top_dense_idx = np.argpartition(-sims, 100)[:100]
        top_dense_idx = top_dense_idx[np.argsort(-sims[top_dense_idx])]
        dense_ids = [doc_ids[int(i)] for i in top_dense_idx]
        t_dense = (time.perf_counter() - t0) * 1000.0

        # BM25 retrieval
        t0 = time.perf_counter()
        b_scores = bm25.get_scores(_tokenize_lexical(q_text))
        top_bm25_idx = np.argpartition(-b_scores, 100)[:100]
        top_bm25_idx = top_bm25_idx[np.argsort(-b_scores[top_bm25_idx])]
        bm25_ids = [doc_ids[int(i)] for i in top_bm25_idx]
        t_bm25 = (time.perf_counter() - t0) * 1000.0

        # Static RRF (alpha=0.50) vs DECO Q-RRF (adaptive alpha(q))
        t0 = time.perf_counter()
        static_ids = _rrf_rank(dense_ids, bm25_ids, alpha=0.50, k=60, top_n=100)
        t_static = t_dense + t_bm25 + (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        alpha_q = compute_lexical_specificity(q_text, df, num_docs)
        qrrf_ids = _rrf_rank(dense_ids, bm25_ids, alpha=alpha_q, k=60, top_n=100)
        t_qrrf = t_dense + t_bm25 + (time.perf_counter() - t0) * 1000.0

        # Neural cross-encoder reranking on union pool (scored once per unique candidate for fairness)
        t0 = time.perf_counter()
        pool_static = static_ids[:rerank_pool]
        pool_qrrf = qrrf_ids[:rerank_pool]
        union_pool = list(dict.fromkeys(pool_static + pool_qrrf))
        ce_scores = reranker.score_pairs(q_text, [corpus[d][:1000] for d in union_pool])
        ce_map = dict(zip(union_pool, ce_scores, strict=True))
        t_ce = (time.perf_counter() - t0) * 1000.0

        static_reranked = sorted(pool_static, key=lambda d: ce_map[d], reverse=True)
        # Rank-fused reranking for DECO-RAG: fuse Q-RRF rank with Cross-Encoder rank via RRF
        # so out-of-domain MS-MARCO reranker logits never erase strong domain bi-encoder signal.
        ce_ranked_qrrf = sorted(pool_qrrf, key=lambda d: ce_map[d], reverse=True)
        qrrf_reranked = _rrf_rank(pool_qrrf, ce_ranked_qrrf, alpha=0.35, k=60, top_n=len(pool_qrrf))

        ranked_lists = {
            "v0_dense_only": (dense_ids, t_dense),
            "bm25_only": (bm25_ids, t_bm25),
            "v1_static_rrf": (static_ids, t_static),
            "deco_qrrf_only": (qrrf_ids, t_qrrf),
            "v1_static_rrf_rerank": (static_reranked, t_static + t_ce),
            "deco_qrrf_rerank": (qrrf_reranked, t_qrrf + t_ce),
        }

        for m_name, (r_ids, lat) in ranked_lists.items():
            r20 = recall_at_k(r_ids, rel_ids, k=20)
            per_method[m_name]["ndcg10"].append(ndcg_at_k(r_ids, rel_ids, k=10))
            per_method[m_name]["r10"].append(recall_at_k(r_ids, rel_ids, k=10))
            per_method[m_name]["r20"].append(r20)
            per_method[m_name]["mrr"].append(mrr_score(r_ids, rel_ids))
            per_method[m_name]["fail20"].append(1.0 if r20 == 0.0 else 0.0)
            per_method[m_name]["lat_ms"].append(lat)

    summary: dict[str, dict[str, float]] = {}
    dense_fail20 = float(np.mean(per_method["v0_dense_only"]["fail20"]))
    for m_name in methods:
        d = per_method[m_name]
        f20 = float(np.mean(d["fail20"]))
        fail_drop = ((dense_fail20 - f20) / dense_fail20 * 100.0) if dense_fail20 > 0 else 0.0
        summary[m_name] = {
            "ndcg_at_10": float(np.mean(d["ndcg10"])),
            "recall_at_10": float(np.mean(d["r10"])),
            "recall_at_20": float(np.mean(d["r20"])),
            "mrr": float(np.mean(d["mrr"])),
            "top20_failure_rate": f20,
            "top20_failure_drop_pct": fail_drop,
            "latency_p50_ms": float(np.percentile(d["lat_ms"], 50)),
            "latency_p95_ms": float(np.percentile(d["lat_ms"], 95)),
        }

    # Paired bootstrap test: deco_qrrf_rerank vs v0_dense_only and vs bm25_only on NDCG@10
    rng = np.random.default_rng(42)
    deco_ndcg = np.array(per_method["deco_qrrf_rerank"]["ndcg10"])
    sig: dict[str, dict[str, float]] = {}
    for base in ("v0_dense_only", "bm25_only", "v1_static_rrf"):
        diffs = deco_ndcg - np.array(per_method[base]["ndcg10"])
        obs = float(np.mean(diffs))
        signs = rng.choice([-1.0, 1.0], size=(2000, len(diffs)))
        perm = np.mean(signs * diffs[None, :], axis=1)
        p_val = float((np.sum(perm >= obs) + 1.0) / 2001.0)
        sig[base] = {"delta_ndcg10": obs, "p_value": p_val}

    return {
        "benchmark": f"BEIR-{dataset_name}",
        "num_docs": num_docs,
        "num_queries": len(qids),
        "embedding_model": embedding_model,
        "reranker_model": reranker_model,
        "rerank_pool": rerank_pool,
        "summary": summary,
        "significance_vs_deco_qrrf_rerank": sig,
    }


def run_beir_scifact_benchmark(
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_pool: int = 50,
    max_queries: int | None = None,
    cache_dir: Path = Path("data/beir/scifact"),
) -> dict[str, Any]:
    return run_beir_benchmark(
        dataset_name="scifact",
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        rerank_pool=rerank_pool,
        max_queries=max_queries,
        cache_dir=cache_dir,
    )
