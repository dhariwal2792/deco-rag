"""Phase 2 Research Experiments (E3, E4, E5) on Real Neural Backbone (BGE + MiniLM + DistilRoBERTa-NLI).

- E3: 20-Seed Monte Carlo 4-CRC Resampling (cal=60, test=100) vs. TRAQ Binary CRC across alpha in {0.05..0.25}
- E4: Cross-Domain Distribution Shift (calibrate on Domain Group A -> test blind on Domain Group B, and reverse)
- E5: Corpus Scale & Real Distractor Stress Test (N = 59 -> 159 -> 309 -> 559 docs using real BEIR abstracts)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import crc_controlled_risk_loss, epistemic_risk_loss
from decorag.eval.runner import load_benchmark_bundle, run_benchmark
from decorag.pipelines import (
    V0NaiveRAGPipeline,
    V1HybridRAGPipeline,
    V2DecoRAGPipeline,
    V15aScalarConflictPipeline,
    V15bBinaryConformalPipeline,
    V15dNewestOnlyPipeline,
    V15eActiveNewestPipeline,
)
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_4state_crc,
    calibrate_binary_crc,
    predict_4state_action,
)
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EpistemicAction,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore

# Two disjoint enterprise domain groups for E4 Cross-Domain Distribution Shift
_DOMAIN_A_CATS = frozenset({"exact_sku_table", "supersession", "prompt_injection", "clean_multi_doc"})
_DOMAIN_B_CATS = frozenset({"scope_disjoint", "active_conflict", "unanswerable", "acl_restricted"})


def _domain_group_by_topic(doc_ids: list[str], query_text: str) -> str:
    """Partition queries into two topical domain clusters (Hardware/Legal/Compliance vs. Cloud/HR/Ops/Security)."""
    q = query_text.lower()
    joined = " ".join(doc_ids).lower() + " " + q
    hardware_legal_keys = (
        "sku-", "err_", "thermosense", "flowmeter", "edgegateway", "refund",
        "warranty", "dsar", "privacy", "battery", "modbus", "calibration", "bracket", "sla",
    )
    if any(k in joined for k in hardware_legal_keys):
        return "Domain_A_Hardware_Legal"
    return "Domain_B_Cloud_Ops_HR"


def run_e3_e4_conformal_studies(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    n_seeds: int = 20,
) -> dict[str, Any]:
    """Precompute real neural (coverage, conflict, scope_split) signals once over all 200 queries,
    then run E3 (20-seed Monte Carlo CRC) and E4 (Cross-Domain Distribution Shift).
    """
    _, docs, queries = load_benchmark_bundle(dataset_path)
    llm = LocalExtractiveLLM()

    # Precompute DECO-RAG neural signals once per query (deterministic, zero leakage!)
    deco = V2DecoRAGPipeline(
        embedder=embedder,
        llm=llm,
        store=MemoryVectorStore(),
        neural_reranker=reranker,
        neural_nli=nli,
    )
    deco.index_documents(docs)

    # Also precompute TRAQ Binary Conformal coverage scores once per query
    traq = V15bBinaryConformalPipeline(
        embedder=embedder,
        llm=llm,
        store=MemoryVectorStore(),
        neural_reranker=reranker,
    )
    traq.index_documents(docs)

    deco_pts: list[CalibrationPoint] = []
    traq_pts: list[CalibrationPoint] = []
    query_domains: list[str] = []

    for bq in queries:
        req = QueryRequest(
            query_id=bq.query_id,
            query=bq.query,
            tenant_id=bq.tenant_id,
            user_role=bq.user_role,
        )
        _, sp, cov_deco = deco._run_retrieval_and_spodeg(req, timings={})
        deco_pts.append(
            CalibrationPoint(
                query_id=bq.query_id,
                coverage_score=cov_deco,
                conflict_score=sp.max_conflict_score,
                has_scope_split=bool(sp.scope_disjoint_pairs),
                expected_action=bq.expected_action,
            )
        )
        _, cov_traq = traq._retrieve_and_score(req)
        traq_pts.append(
            CalibrationPoint(
                query_id=bq.query_id,
                coverage_score=cov_traq,
                conflict_score=0.0,
                has_scope_split=False,
                expected_action=bq.expected_action,
            )
        )
        query_domains.append(_domain_group_by_topic(bq.relevant_doc_ids, bq.query))

    # --- E3: 20-Seed Random Exchangeable Resampling (cal=60, test=100 from 160 non-dev pool, or full 200) ---
    # Exclude dev split (40 queries) so dev never contaminates cal/test resampling -> pool = 160 (60 cal / 100 test)
    non_dev_indices = [i for i, bq in enumerate(queries) if bq.split != "dev"]
    alphas = [0.05, 0.10, 0.15, 0.20, 0.25]
    e3_summary: dict[str, dict[str, Any]] = {}

    for alpha in alphas:
        deco_risks, deco_crc_risks, deco_accs, deco_utils = [], [], [], []
        traq_risks, traq_accs, traq_utils = [], [], []
        bf_risks, bf_crc_risks, bf_accs, bf_utils = [], [], [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + seed)
            perm = rng.permutation(non_dev_indices)
            cal_idx = perm[:60]
            test_idx = perm[60:160]

            # DECO-RAG 4-CRC
            d_cal = [deco_pts[i] for i in cal_idx]
            d_test = [deco_pts[i] for i in test_idx]
            params = calibrate_4state_crc(d_cal, alpha=alpha)
            d_preds = [
                predict_4state_action(
                    p.coverage_score, p.conflict_score, p.has_scope_split,
                    params.lambda_cov, params.lambda_conf,
                )
                for p in d_test
            ]
            d_loss = [epistemic_risk_loss(p.expected_action, pred) for p, pred in zip(d_test, d_preds, strict=True)]
            d_crc_loss = [crc_controlled_risk_loss(p.expected_action, pred) for p, pred in zip(d_test, d_preds, strict=True)]
            d_acc = [1.0 if p.expected_action == pred else 0.0 for p, pred in zip(d_test, d_preds, strict=True)]
            ans_gt = [
                (p, pred)
                for p, pred in zip(d_test, d_preds, strict=True)
                if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)
            ]
            d_util = sum(1.0 for p, pred in ans_gt if p.expected_action == pred) / max(1, len(ans_gt))

            deco_risks.append(float(np.mean(d_loss)))
            deco_crc_risks.append(float(np.mean(d_crc_loss)))
            deco_accs.append(float(np.mean(d_acc)))
            deco_utils.append(float(d_util))

            # Binary CRC (Abstention-Only)
            t_cal = [traq_pts[i] for i in cal_idx]
            t_test = [traq_pts[i] for i in test_idx]
            lam_bin, _ = calibrate_binary_crc(t_cal, alpha=alpha, full_loss=False)
            t_preds = [
                EpistemicAction.ABSTAIN if p.coverage_score < lam_bin else EpistemicAction.ANSWER
                for p in t_test
            ]
            t_loss = [epistemic_risk_loss(p.expected_action, pred) for p, pred in zip(t_test, t_preds, strict=True)]
            t_acc = [1.0 if p.expected_action == pred else 0.0 for p, pred in zip(t_test, t_preds, strict=True)]
            t_ans = [(p, pr) for p, pr in zip(t_test, t_preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            t_util = sum(1.0 for p, pr in t_ans if pr == EpistemicAction.ANSWER) / max(1, len(t_ans))
            traq_risks.append(float(np.mean(t_loss)))
            traq_accs.append(float(np.mean(t_acc)))
            traq_utils.append(float(t_util))

            # Binary CRC (Full-Loss — fair matched-risk baseline!)
            lam_bf, _ = calibrate_binary_crc(t_cal, alpha=alpha, full_loss=True)
            bf_preds = [
                EpistemicAction.ABSTAIN if p.coverage_score < lam_bf else EpistemicAction.ANSWER
                for p in t_test
            ]
            bf_loss = [epistemic_risk_loss(p.expected_action, pred) for p, pred in zip(t_test, bf_preds, strict=True)]
            bf_crc_loss = [crc_controlled_risk_loss(p.expected_action, pred) for p, pred in zip(t_test, bf_preds, strict=True)]
            bf_acc = [1.0 if p.expected_action == pred else 0.0 for p, pred in zip(t_test, bf_preds, strict=True)]
            bf_ans = [(p, pr) for p, pr in zip(t_test, bf_preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            bf_util = sum(1.0 for p, pr in bf_ans if pr == EpistemicAction.ANSWER) / max(1, len(bf_ans))
            bf_risks.append(float(np.mean(bf_loss)))
            bf_crc_risks.append(float(np.mean(bf_crc_loss)))
            bf_accs.append(float(np.mean(bf_acc)))
            bf_utils.append(float(bf_util))

        e3_summary[f"{alpha:.2f}"] = {
            "alpha": alpha,
            "n_seeds": n_seeds,
            "deco_risk_mean": float(np.mean(deco_risks)),
            "deco_risk_std": float(np.std(deco_risks)),
            "deco_crc_risk_mean": float(np.mean(deco_crc_risks)),
            "deco_crc_risk_std": float(np.std(deco_crc_risks)),
            "deco_acc_mean": float(np.mean(deco_accs)),
            "deco_acc_std": float(np.std(deco_accs)),
            "deco_utility_mean": float(np.mean(deco_utils)),
            "deco_bound_holds_in_expectation": bool(np.mean(deco_crc_risks) <= alpha + 1e-9),
            "bin_abs_risk_mean": float(np.mean(traq_risks)),
            "bin_abs_risk_std": float(np.std(traq_risks)),
            "bin_abs_acc_mean": float(np.mean(traq_accs)),
            "bin_abs_utility_mean": float(np.mean(traq_utils)),
            "bin_full_risk_mean": float(np.mean(bf_risks)),
            "bin_full_risk_std": float(np.std(bf_risks)),
            "bin_full_crc_risk_mean": float(np.mean(bf_crc_risks)),
            "bin_full_acc_mean": float(np.mean(bf_accs)),
            "bin_full_utility_mean": float(np.mean(bf_utils)),
        }

    # --- E4: Cross-Domain Distribution Shift (Domain A -> Domain B and Domain B -> Domain A) ---
    dom_a_idx = [i for i in non_dev_indices if query_domains[i] == "Domain_A_Hardware_Legal"]
    dom_b_idx = [i for i in non_dev_indices if query_domains[i] == "Domain_B_Cloud_Ops_HR"]

    e4_results: list[dict[str, Any]] = []
    for direction, cal_i, test_i in (
        ("Hardware_Legal -> Cloud_Ops_HR", dom_a_idx, dom_b_idx),
        ("Cloud_Ops_HR -> Hardware_Legal", dom_b_idx, dom_a_idx),
    ):
        for alpha in (0.05, 0.10):
            params = calibrate_4state_crc([deco_pts[i] for i in cal_i], alpha=alpha)
            d_test = [deco_pts[i] for i in test_i]
            preds = [
                predict_4state_action(
                    p.coverage_score, p.conflict_score, p.has_scope_split,
                    params.lambda_cov, params.lambda_conf,
                )
                for p in d_test
            ]
            risk = float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, preds, strict=True)]))
            acc = float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, preds, strict=True)]))
            # Compare against TRAQ under the same domain shift
            lam_bin, _ = calibrate_binary_crc([traq_pts[i] for i in cal_i], alpha=alpha)
            t_test = [traq_pts[i] for i in test_i]
            t_preds = [EpistemicAction.ABSTAIN if p.coverage_score < lam_bin else EpistemicAction.ANSWER for p in t_test]
            t_risk = float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(t_test, t_preds, strict=True)]))
            t_acc = float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(t_test, t_preds, strict=True)]))
            e4_results.append(
                {
                    "direction": direction,
                    "alpha": alpha,
                    "n_cal": len(cal_i),
                    "n_test": len(test_i),
                    "deco_risk": risk,
                    "deco_acc": acc,
                    "traq_risk": t_risk,
                    "traq_acc": t_acc,
                }
            )

    return {
        "e3_monte_carlo_20seeds": e3_summary,
        "e4_cross_domain_shift": e4_results,
    }


def run_e5_distractor_stress_test(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    scifact_cache: Path = Path("data/beir/scifact/scifact_cached.json"),
    distractor_counts: tuple[int, ...] = (0, 100, 250, 500),
) -> list[dict[str, Any]]:
    """E5: Flood the enterprise corpus with up to 500 real BEIR SciFact documents and re-evaluate on blind test."""
    raw_bench = json.loads(dataset_path.read_text(encoding="utf-8"))
    _, base_docs, _ = load_benchmark_bundle(dataset_path)
    llm = LocalExtractiveLLM()

    # Load real natural-language distractor documents from cached BEIR SciFact
    scifact = json.loads(scifact_cache.read_text(encoding="utf-8"))
    sci_items = sorted(scifact["corpus"].items())
    distractor_docs: list[SourceDocument] = [
        SourceDocument(
            doc_id=f"distractor_sci_{did}",
            title=f"External Technical Abstract {did}",
            content=text[:900],
            authority=AuthorityTier.INTERNAL_WIKI,
            status=DocumentStatus.ACTIVE,
        )
        for did, text in sci_items[: max(distractor_counts)]
    ]

    tmp_dir = Path("results/phase2_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for n_dist in distractor_counts:
        combined_docs = base_docs + distractor_docs[:n_dist]
        corpus_file = tmp_dir / f"corpus_plus_{n_dist}.json"
        bench_file = tmp_dir / f"bench_plus_{n_dist}.json"
        corpus_file.write_text(
            json.dumps([d.model_dump(mode="json") for d in combined_docs]),
            encoding="utf-8",
        )
        mutated_bench = dict(raw_bench)
        mutated_bench["corpus_path"] = str(corpus_file.resolve())
        bench_file.write_text(json.dumps(mutated_bench), encoding="utf-8")

        pipelines = [
            V0NaiveRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore()),
            V1HybridRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker),
            V15aScalarConflictPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker, neural_nli=nli),
            V15dNewestOnlyPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli),
            V15eActiveNewestPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli),
            V15bBinaryConformalPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker),
            V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli),
        ]

        for pipe in pipelines:
            sc = run_benchmark(pipe, bench_file, split="test", top_k=5)
            m = sc.metrics
            rows.append(
                {
                    "n_distractors": n_dist,
                    "total_docs": len(combined_docs),
                    "pipeline": pipe.name,
                    "ndcg_at_10": m["ndcg_at_10"],
                    "action_accuracy": m["action_accuracy"],
                    "epistemic_risk": m["epistemic_risk"],
                    "forbidden_leak_rate": m["forbidden_leak_rate"],
                    "latency_p50_ms": m["latency_p50_ms"],
                }
            )
    return rows


def main() -> None:
    dataset_path = Path("data/benchmarks/scope_conflict_200.json")
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")

    print("=== Running E3 (20-seed 4-CRC resampling) & E4 (Cross-Domain Shift) ===")
    e3_e4 = run_e3_e4_conformal_studies(dataset_path, embedder, reranker, nli, n_seeds=20)

    print("\n--- E3: 20-Seed Monte Carlo 4-CRC vs. Binary CRC (cal=60, test=100) ---")
    for k, v in e3_e4["e3_monte_carlo_20seeds"].items():
        print(
            f"alpha={k} | DECO L_CRC={v['deco_crc_risk_mean']:.3f}+/-{v['deco_crc_risk_std']:.3f} L_full={v['deco_risk_mean']:.3f} "
            f"(holds={v['deco_bound_holds_in_expectation']}) Acc={v['deco_acc_mean']:.3f} Util={v['deco_utility_mean']:.3f} "
            f"|| BinAbs Risk={v['bin_abs_risk_mean']:.3f} Acc={v['bin_abs_acc_mean']:.3f} "
            f"|| BinFull L_CRC={v['bin_full_crc_risk_mean']:.3f} Acc={v['bin_full_acc_mean']:.3f} Util={v['bin_full_utility_mean']:.3f}"
        )

    print("\n--- E4: Cross-Domain Distribution Shift ---")
    for row in e3_e4["e4_cross_domain_shift"]:
        print(
            f"{row['direction']} (a={row['alpha']:.2f}, cal={row['n_cal']}, test={row['n_test']}) | "
            f"DECO Risk={row['deco_risk']:.3f} Acc={row['deco_acc']:.3f} || "
            f"TRAQ Risk={row['traq_risk']:.3f} Acc={row['traq_acc']:.3f}"
        )

    print("\n=== Running E5 (Corpus Scale & Distractor Stress Test: 0, 100, 250, 500 distractors) ===")
    e5_rows = run_e5_distractor_stress_test(dataset_path, embedder, reranker, nli)
    for r in e5_rows:
        print(
            f"docs={r['total_docs']:3d} (+{r['n_distractors']:3d}) | {r['pipeline']:22s} | "
            f"NDCG@10={r['ndcg_at_10']:.3f} Acc={r['action_accuracy']:.3f} "
            f"Risk={r['epistemic_risk']:.3f} Leak={r['forbidden_leak_rate']:.3f} p50={r['latency_p50_ms']:.1f}ms"
        )

    out_path = Path("results/phase2_e3_e4_e5.json")
    out_path.write_text(
        json.dumps({"e3_e4": e3_e4, "e5_distractor_stress": e5_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved Phase 2 E3/E4/E5 results -> {out_path}")


if __name__ == "__main__":
    main()
