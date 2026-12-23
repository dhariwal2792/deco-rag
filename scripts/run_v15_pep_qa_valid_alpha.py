"""Reproducible script for PEP-RealWorld-60 QA at mathematically feasible CRC budgets (alpha=0.10, 0.15).

Because PEP-RealWorld-60 has n_cal=18, the finite-sample CRC lower bound is 1/(18+1) = 0.0526 > 0.05,
making alpha=0.05 mathematically infeasible for every CRC method. This script evaluates all baselines
and DECO-RAG at alpha in {0.10, 0.15} using Ollama qwen2.5:7b (or local_extractive if --no-llm).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import (
    check_forbidden_leak,
    check_required_substrings,
    crc_controlled_risk_loss,
    epistemic_risk_loss,
)
from decorag.pipelines import (
    V0NaiveRAGPipeline,
    V1HybridRAGPipeline,
    V2DecoRAGPipeline,
    V15aScalarConflictPipeline,
    V15bBinaryConformalPipeline,
)
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import BaseLLM, LocalExtractiveLLM, OllamaLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import BenchmarkQuery, EpistemicAction, QueryRequest
from decorag.storage.memory import MemoryVectorStore
from scripts.run_v15_self_defending_and_peps import _paired_p_value, load_auto_extracted_peps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PEP-RealWorld-60 QA at valid finite-sample CRC alpha.")
    parser.add_argument("--bench", type=Path, default=Path("data/benchmarks/pep_real_world_60.json"))
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:7b")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/v15_colab/v15_pep_qa_valid_alpha.json"))
    args = parser.parse_args()

    raw = json.loads(args.bench.read_text(encoding="utf-8"))
    docs = load_auto_extracted_peps(Path(raw["corpus_dir"]), max_chars=14000)
    queries = [BenchmarkQuery.model_validate(q) for q in raw["queries"]]
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]

    embedder = SentenceTransformersEmbedder(args.embed_model)
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    llm: BaseLLM = LocalExtractiveLLM() if args.no_llm else OllamaLLM(model=args.ollama_model)

    def _run_pipe(pipe: Any) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
        pipe.index_documents(docs)
        if hasattr(pipe, "calibrate"):
            pipe.calibrate(cal_q)
        accs, l_crcs, l_fulls, fhs, all_fhs, sup_fhs, sup_leaks, util_hits, cond_hits = [], [], [], [], [], [], [], [], []
        for bq in test_q:
            resp = pipe.query(
                QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            )
            accs.append(1.0 if resp.action == bq.expected_action else 0.0)
            l_crcs.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
            l_fulls.append(epistemic_risk_loss(bq.expected_action, resp.action))
            fh = check_required_substrings(resp.answer, bq.required_answer_substrings)
            lk = check_forbidden_leak(resp.answer, bq.forbidden_answer_substrings)
            if bq.required_answer_substrings:
                fhs.append(fh)
            all_fhs.append(fh if bq.required_answer_substrings else (1.0 if resp.action == EpistemicAction.ABSTAIN else 0.0))
            if bq.category == "supersession":
                sup_fhs.append(fh)
                sup_leaks.append(lk)
            if bq.expected_action == EpistemicAction.CONDITIONAL:
                cond_hits.append(1.0 if resp.action == EpistemicAction.CONDITIONAL else 0.0)
            if bq.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL):
                util_hits.append(1.0 if resp.action == bq.expected_action else 0.0)
        return (
            {
                "action_accuracy": float(np.mean(accs)),
                "l_crc": float(np.mean(l_crcs)),
                "l_full": float(np.mean(l_fulls)),
                "utility": float(np.mean(util_hits)),
                "fact_hit": float(np.mean(fhs)),
                "supersession_fact_hit": float(np.mean(sup_fhs)),
                "supersession_stale_leak": float(np.mean(sup_leaks)),
                "conditional_recall": float(np.mean(cond_hits)),
            },
            np.asarray(accs),
            np.asarray(l_crcs),
            np.asarray(all_fhs),
        )

    base_res: dict[str, Any] = {}
    base_vecs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, pipe in (
        ("v0_naive", V0NaiveRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore())),
        ("v1_hybrid", V1HybridRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker)),
        ("v1.5a_scalar_credibility", V15aScalarConflictPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker)),
    ):
        s, av, rv, cv = _run_pipe(pipe)
        base_res[name] = s
        base_vecs[name] = (av, rv, cv)

    out: dict[str, Any] = {
        "n_docs": len(docs),
        "n_cal": len(cal_q),
        "n_test": len(test_q),
        "min_feasible_alpha": 1.0 / (len(cal_q) + 1),
        "llm": "local_extractive" if args.no_llm else args.ollama_model,
        "by_alpha": {},
    }

    for alpha in (0.10, 0.15):
        summary = dict(base_res)
        vecs = dict(base_vecs)
        for name, pipe in (
            ("v1.5b_binary_crc_abs", V15bBinaryConformalPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=alpha, full_loss=False, neural_reranker=reranker)),
            ("v1.5b_binary_crc_full", V15bBinaryConformalPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=alpha, full_loss=True, neural_reranker=reranker)),
            ("v2_deco_rag", V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=alpha, neural_reranker=reranker, neural_nli=nli)),
        ):
            s, av, rv, cv = _run_pipe(pipe)
            summary[name] = s
            vecs[name] = (av, rv, cv)

        sig: dict[str, dict[str, float]] = {}
        da, dr, dc = vecs["v2_deco_rag"]
        for name, (ba, br, bc) in vecs.items():
            if name == "v2_deco_rag":
                continue
            sig[name] = {
                "delta_acc": float(np.mean(da - ba)),
                "p_acc": _paired_p_value(da, ba, higher_is_better=True),
                "delta_l_crc": float(np.mean(dr - br)),
                "p_l_crc": _paired_p_value(dr, br, higher_is_better=False),
                "delta_content": float(np.mean(dc - bc)),
                "p_content": _paired_p_value(dc, bc, higher_is_better=True),
            }
        out["by_alpha"][f"{alpha:.2f}"] = {"summary": summary, "significance_vs_deco": sig}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
