"""Priority #4 GPU Benchmark: Technical/Exact-Term Retrieval (BEIR) + 5,000-Doc Enterprise Scale Stress Test.

1. 5,000-Document Enterprise Scale Stress Test:
   - Embeds 59 core enterprise documents + 4,941 realistic in-domain corporate policy/SOP/table
     near-duplicate background documents (total N=5,000 docs, >6,500 chunks) on GPU.
   - Measures indexing throughput, Q-RRF + SPODEG + 4-CRC p50/p95 query latency, Action Acc,
     L_CRC risk, Utility, and Recall@10 vs. Naive Dense and Static-RRF!
2. Technical / Multi-Domain BEIR Retrieval (SciFact + NFCorpus + FiQA with full Stage-1 Q-RRF + Cross-Encoder):
   - Compares BM25, Dense-Only (BGE-large), Static-RRF, Q-RRF, and Q-RRF + Cross-Encoder Reranker
     with paired permutation significance tests.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import (
    crc_controlled_risk_loss,
    epistemic_risk_loss,
    ndcg_at_k,
    recall_at_k,
)
from decorag.eval.runner import load_benchmark_bundle
from decorag.pipelines import V0NaiveRAGPipeline, V1HybridRAGPipeline, V2DecoRAGPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.retrieval.qrrf import compute_lexical_specificity, fuse_rrf, rerank_candidates
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EpistemicAction,
    EvidenceScope,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore

_DOMAINS = [
    ("HR", "Human Resources", ["leave", "onboarding", "remote work", "stipend", "benefits", "probation", "payroll"]),
    ("SEC", "Information Security", ["mfa", "vpn", "encryption", "audit log", "incident", "firewall", "key rotation"]),
    ("OPS", "Cloud Operations", ["sla", "failover", "backup", "rate limit", "deploy", "on-call", "monitoring"]),
    ("FIN", "Finance & Billing", ["invoice", "expense", "reimbursement", "procurement", "vendor", "tax", "credit"]),
    ("ENG", "Engineering Standards", ["api", "schema", "release", "deprecation", "testing", "telemetry", "quota"]),
]
_REGIONS = ["US", "EU", "APAC", "LATAM", "GLOBAL"]


def generate_in_domain_background_docs(n_docs: int = 4941, seed: int = 42) -> list[SourceDocument]:
    """Generate realistic in-domain corporate policy/SOP/SKU documents (NOT off-topic biomedical abstracts)."""
    rng = np.random.default_rng(seed)
    docs: list[SourceDocument] = []
    for i in range(n_docs):
        code, dept, topics = _DOMAINS[i % len(_DOMAINS)]
        topic = topics[(i // len(_DOMAINS)) % len(topics)]
        reg = _REGIONS[i % len(_REGIONS)]
        yr = 2022 + (i % 5)
        days = int(rng.integers(3, 95))
        pct = int(rng.integers(5, 40))
        fee = int(rng.integers(50, 2500))
        sku = f"ENT-{code}-{1000 + i}"
        title = f"{code}-{1000 + i}: {dept} {topic.title()} Standard Operating Procedure ({reg}, {yr})"
        content = (
            f"# {title}\n\n"
            f"Policy Identifier: {sku}. Applies to {dept} teams operating in region {reg} effective {yr}-01-15.\n"
            f"All requests concerning {topic} must be logged in the internal governance portal within {days} business days. "
            f"Standard administrative allocation is ${fee} per quarter with a {pct}% compliance reserve. "
            f"Exceptions require written sign-off from the {dept} director and quarterly audit review."
        )
        scope = EvidenceScope(region=None if reg == "GLOBAL" else reg)
        docs.append(
            SourceDocument(
                doc_id=f"bg_{code.lower()}_{i:05d}",
                title=title,
                content=content,
                authority=AuthorityTier.OFFICIAL_POLICY,
                status=DocumentStatus.ACTIVE,
                effective_date=date(yr, 1, 15),
                scope=scope,
            )
        )
    return docs


def run_scale_5000_benchmark(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    n_total_docs: int = 5000,
) -> dict[str, Any]:
    _, core_docs, queries = load_benchmark_bundle(dataset_path)
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    n_bg = max(0, n_total_docs - len(core_docs))
    bg_docs = generate_in_domain_background_docs(n_bg)
    all_docs = core_docs + bg_docs
    llm = LocalExtractiveLLM()

    print(f"  [Scale] Indexing {len(all_docs)} in-domain enterprise documents...", flush=True)
    # Build shared store embeddings once for fair timing comparison, then measure per-pipeline latency
    t_idx0 = time.perf_counter()
    deco = V2DecoRAGPipeline(
        embedder=embedder,
        llm=llm,
        store=MemoryVectorStore(),
        alpha=0.05,
        neural_reranker=reranker,
        neural_nli=nli,
    )
    n_chunks = deco.index_documents(all_docs)
    idx_sec = time.perf_counter() - t_idx0
    print(f"  [Scale] Indexed {len(all_docs)} docs ({n_chunks} chunks) in {idx_sec:.2f}s ({len(all_docs)/max(0.01, idx_sec):.0f} docs/s).", flush=True)

    t_cal0 = time.perf_counter()
    deco.calibrate(cal_q)
    cal_sec = time.perf_counter() - t_cal0

    # Evaluate DECO-RAG on blind test=100 at 5,000-doc scale
    lat_ms, accs, l_crcs, l_fulls, util_hits, r10s, n10s = [], [], [], [], [], [], []
    for bq in test_q:
        t0 = time.perf_counter()
        resp = deco.query(
            QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
        )
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        accs.append(1.0 if resp.action == bq.expected_action else 0.0)
        l_crcs.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
        l_fulls.append(epistemic_risk_loss(bq.expected_action, resp.action))
        if bq.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL):
            util_hits.append(1.0 if resp.action == bq.expected_action else 0.0)
        if bq.relevant_doc_ids:
            ret_ids = [ev.chunk.doc_id for ev in resp.retrieved]
            r10s.append(recall_at_k(ret_ids, bq.relevant_doc_ids, k=10))
            n10s.append(ndcg_at_k(ret_ids, bq.relevant_doc_ids, k=10))

    # Compare against Naive Dense & Hybrid on exact same 5,000-doc corpus (reusing precomputed embeddings via store clone)
    naive = V0NaiveRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore())
    naive._store = deco._store
    hybrid = V1HybridRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker)
    hybrid._store = deco._store

    def _eval_baseline(pipe: Any) -> dict[str, float]:
        b_lat, b_acc, b_risk, b_r10, b_n10 = [], [], [], [], []
        for bq in test_q:
            t0 = time.perf_counter()
            resp = pipe.query(
                QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            )
            b_lat.append((time.perf_counter() - t0) * 1000.0)
            b_acc.append(1.0 if resp.action == bq.expected_action else 0.0)
            b_risk.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
            if bq.relevant_doc_ids:
                ret_ids = [ev.chunk.doc_id for ev in resp.retrieved]
                b_r10.append(recall_at_k(ret_ids, bq.relevant_doc_ids, k=10))
                b_n10.append(ndcg_at_k(ret_ids, bq.relevant_doc_ids, k=10))
        return {
            "action_accuracy": float(np.mean(b_acc)),
            "l_crc": float(np.mean(b_risk)),
            "recall_at_10": float(np.mean(b_r10)),
            "ndcg_at_10": float(np.mean(b_n10)),
            "p50_ms": float(np.percentile(b_lat, 50)),
            "p95_ms": float(np.percentile(b_lat, 95)),
        }

    return {
        "n_docs": len(all_docs),
        "n_chunks": n_chunks,
        "index_seconds": idx_sec,
        "docs_per_second": len(all_docs) / max(0.01, idx_sec),
        "calibration_seconds": cal_sec,
        "v0_naive": _eval_baseline(naive),
        "v1_hybrid": _eval_baseline(hybrid),
        "v2_deco_rag": {
            "action_accuracy": float(np.mean(accs)),
            "l_crc": float(np.mean(l_crcs)),
            "l_full": float(np.mean(l_fulls)),
            "utility": float(np.mean(util_hits)),
            "recall_at_10": float(np.mean(r10s)),
            "ndcg_at_10": float(np.mean(n10s)),
            "p50_ms": float(np.percentile(lat_ms, 50)),
            "p95_ms": float(np.percentile(lat_ms, 95)),
        },
    }


def run_beir_reranked_eval(
    dataset_name: str,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    max_docs: int = 5500,
    max_queries: int = 300,
) -> dict[str, Any]:
    """Download a public BEIR dataset from HuggingFace (BeIR/*) and compare:
    BM25, Dense-Only (BGE-large), Static-RRF, Q-RRF, Dense+Reranker, and Full Stage-1 Q-RRF+Reranker.
    """
    from datasets import load_dataset

    print(f"\n  [BEIR:{dataset_name}] Loading corpus, queries, and qrels from HuggingFace...", flush=True)
    corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus")
    queries_ds = load_dataset(f"BeIR/{dataset_name}", "queries", split="queries")
    qrels_ds = load_dataset(f"BeIR/{dataset_name}-qrels", split="test")

    qrels: dict[str, set[str]] = {}
    needed_docs: set[str] = set()
    for row in qrels_ds:
        if int(row["score"]) > 0:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            qrels.setdefault(qid, set()).add(did)
            needed_docs.add(did)

    # Pick up to max_queries test queries with qrels
    q_map = {str(r["_id"]): str(r["text"]) for r in queries_ds}
    eval_qids = [qid for qid in qrels if qid in q_map][:max_queries]

    # Ensure all relevant docs are included plus corpus docs up to max_docs
    docs: list[SourceDocument] = []
    seen: set[str] = set()
    for row in corpus_ds:
        did = str(row["_id"])
        if did in needed_docs:
            docs.append(
                SourceDocument(
                    doc_id=did,
                    title=str(row.get("title", "")),
                    content=str(row.get("text", ""))[:1800],
                    authority=AuthorityTier.OFFICIAL_POLICY,
                    status=DocumentStatus.ACTIVE,
                    effective_date=date(2024, 1, 1),
                )
            )
            seen.add(did)
    for row in corpus_ds:
        if len(docs) >= max_docs:
            break
        did = str(row["_id"])
        if did in seen:
            continue
        docs.append(
            SourceDocument(
                doc_id=did,
                title=str(row.get("title", "")),
                content=str(row.get("text", ""))[:1800],
                authority=AuthorityTier.OFFICIAL_POLICY,
                status=DocumentStatus.ACTIVE,
                effective_date=date(2024, 1, 1),
            )
        )
        seen.add(did)

    print(f"  [BEIR:{dataset_name}] Indexing {len(docs)} docs & evaluating {len(eval_qids)} queries...", flush=True)
    from decorag.schemas import EvidenceChunk

    chunks = [
        EvidenceChunk(
            chunk_id=f"{d.doc_id}::0",
            doc_id=d.doc_id,
            title=d.title,
            text=f"{d.title}\n{d.content}".strip(),
            chunk_index=0,
            authority=d.authority,
            status=d.status,
            effective_date=d.effective_date,
        )
        for d in docs
    ]
    store = MemoryVectorStore()
    embs = embedder.embed_texts([c.text for c in chunks])
    store.add_chunks(chunks, embs)
    df, n_chunks = store.document_frequencies()

    methods: dict[str, list[float]] = {
        "bm25": [],
        "dense_bge_large": [],
        "static_rrf": [],
        "qrrf_stage1": [],
        "dense_plus_reranker": [],
        "qrrf_plus_reranker": [],
    }

    for qid in eval_qids:
        q = q_map[qid]
        gold = list(qrels[qid])
        q_vec = embedder.embed_query(q)
        dense_hits = store.dense_search(q_vec, top_k=30, enforce_acl=False)
        bm25_hits = store.bm25_search(q, top_k=30, enforce_acl=False)

        alpha_q = compute_lexical_specificity(q, df, n_chunks)
        s_rrf = fuse_rrf(dense_hits, bm25_hits, alpha=0.50, k=60, use_status_prior=False, top_n=25)
        q_rrf = fuse_rrf(dense_hits, bm25_hits, alpha=alpha_q, k=60, use_status_prior=False, top_n=25)

        d_rerank = rerank_candidates(q, dense_hits[:25], df, n_chunks, top_k=10, neural_reranker=reranker)
        q_rerank = rerank_candidates(q, q_rrf, df, n_chunks, top_k=10, neural_reranker=reranker)

        methods["bm25"].append(ndcg_at_k([h.chunk.doc_id for h in bm25_hits], gold, k=10))
        methods["dense_bge_large"].append(ndcg_at_k([h.chunk.doc_id for h in dense_hits], gold, k=10))
        methods["static_rrf"].append(ndcg_at_k([h.chunk.doc_id for h in s_rrf], gold, k=10))
        methods["qrrf_stage1"].append(ndcg_at_k([h.chunk.doc_id for h in q_rrf], gold, k=10))
        methods["dense_plus_reranker"].append(ndcg_at_k([h.chunk.doc_id for h in d_rerank], gold, k=10))
        methods["qrrf_plus_reranker"].append(ndcg_at_k([h.chunk.doc_id for h in q_rerank], gold, k=10))

    summary = {m: float(np.mean(vals)) for m, vals in methods.items()}
    # Paired permutation p-value: qrrf_plus_reranker vs dense_bge_large & static_rrf
    a_qr = np.asarray(methods["qrrf_plus_reranker"])
    a_dn = np.asarray(methods["dense_bge_large"])
    a_dr = np.asarray(methods["dense_plus_reranker"])

    def _perm_p(a: np.ndarray, b: np.ndarray) -> float:
        diffs = a - b
        obs = float(np.mean(diffs))
        rng = np.random.default_rng(42)
        signs = rng.choice([-1.0, 1.0], size=(2000, len(diffs)))
        return float((np.sum(np.mean(signs * diffs[None, :], axis=1) >= obs) + 1.0) / 2001.0)

    return {
        "dataset": dataset_name,
        "n_docs": len(docs),
        "n_queries": len(eval_qids),
        "ndcg_at_10": summary,
        "p_qrrf_rerank_vs_dense": _perm_p(a_qr, a_dn),
        "p_qrrf_rerank_vs_dense_rerank": _perm_p(a_qr, a_dr),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Priority #4 Scale (5,000 docs) + BEIR Full Stage-1 Benchmark.")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--n-docs", type=int, default=5000)
    parser.add_argument("--out", type=Path, default=Path("results/v15_scale_and_beir.json"))
    args = parser.parse_args()

    embedder = SentenceTransformersEmbedder(args.embed_model)
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")

    print(f"=== [Priority #4a] {args.n_docs}-Document Enterprise Scale Stress Test ===", flush=True)
    scale_res = run_scale_5000_benchmark(
        Path("data/benchmarks/scope_conflict_200.json"),
        embedder,
        reranker,
        nli,
        n_total_docs=args.n_docs,
    )
    print(f"  5,000-doc DECO-RAG: Acc={scale_res['v2_deco_rag']['action_accuracy']:.3f} L_CRC={scale_res['v2_deco_rag']['l_crc']:.3f} "
          f"Util={scale_res['v2_deco_rag']['utility']:.3f} NDCG@10={scale_res['v2_deco_rag']['ndcg_at_10']:.3f} "
          f"p50={scale_res['v2_deco_rag']['p50_ms']:.1f}ms p95={scale_res['v2_deco_rag']['p95_ms']:.1f}ms", flush=True)
    print(f"  5,000-doc Naive:    Acc={scale_res['v0_naive']['action_accuracy']:.3f} L_CRC={scale_res['v0_naive']['l_crc']:.3f} "
          f"NDCG@10={scale_res['v0_naive']['ndcg_at_10']:.3f} p50={scale_res['v0_naive']['p50_ms']:.1f}ms", flush=True)

    print("\n=== [Priority #4b] BEIR Full Stage-1 Q-RRF + Cross-Encoder Evaluation ===", flush=True)
    beir_res: dict[str, Any] = {}
    for ds_name in ("scifact", "nfcorpus", "fiqa"):
        try:
            r = run_beir_reranked_eval(ds_name, embedder, reranker)
            beir_res[ds_name] = r
            nd = r["ndcg_at_10"]
            print(
                f"  {ds_name:10s} | BM25={nd['bm25']:.4f} Dense={nd['dense_bge_large']:.4f} "
                f"StaticRRF={nd['static_rrf']:.4f} QRRF={nd['qrrf_stage1']:.4f} "
                f"Dense+CE={nd['dense_plus_reranker']:.4f} QRRF+CE={nd['qrrf_plus_reranker']:.4f} "
                f"(p vs Dense={r['p_qrrf_rerank_vs_dense']:.4f})",
                flush=True,
            )
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            beir_res[ds_name] = {"error": str(exc)}
            print(f"  {ds_name:10s} | skipped ({exc})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scale_5000": scale_res, "beir_stage1": beir_res}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
