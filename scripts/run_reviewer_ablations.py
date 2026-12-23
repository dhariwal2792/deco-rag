"""Reviewer-Proofing Ablations & Statistical Audit for DECO-RAG v1.1.

Runs:
1. Regex-free DECO-RAG verification (generic numeric + single modal polarity + NLI)
   plus Fair Binary CRC (Full-Loss) matched-risk utility comparison on ScopeConflict-Bench-200 test=100.
2. Noisy / Missing Metadata Stress Test (0%, 20%, 40%, 60%, 100% dropped metadata over 5 seeds).
3. Stage 4 Security Ablation (Prompt-Injection Firewall sanitization + Span Verifier catch rate).
4. Statistical Audit of Kaggle GPU Scorecards (Holm-Bonferroni adjusted p-values, 95% CIs,
   L_CRC vs L_full breakdown, per-action confusion breakdown, and symmetric leak audit).
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import crc_controlled_risk_loss, epistemic_risk_loss
from decorag.eval.runner import load_benchmark_bundle, run_benchmark
from decorag.pipelines import V2DecoRAGPipeline, V15bBinaryConformalPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_binary_crc,
    calibrate_decoupled_4state_crc,
    predict_4state_action,
)
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EpistemicAction,
    EvidenceScope,
    QueryRequest,
    SourceDocument,
)
from decorag.security.firewall import sanitize_untrusted_text, verify_span_grounding
from decorag.storage.memory import MemoryVectorStore


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def run_regex_free_and_matched_risk_test(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    """Compare regex-free DECO-RAG (1D 4-CRC & Decoupled 4-CRC) vs Binary CRC (Abstention-Only & Full-Loss)."""
    _, docs, queries = load_benchmark_bundle(dataset_path)
    llm = LocalExtractiveLLM()
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]

    # 1. Regex-free DECO-RAG (1D 4-CRC)
    deco = V2DecoRAGPipeline(
        embedder=embedder, llm=llm, store=MemoryVectorStore(),
        alpha=0.05, neural_reranker=reranker, neural_nli=nli,
    )
    sc_deco = run_benchmark(deco, dataset_path, split="test")

    # 2. Precompute points on cal & test for Decoupled 4-CRC (fixed 0.5 split) and Fair Binary CRC (Full-Loss)
    bin_pipe = V15bBinaryConformalPipeline(
        embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker,
    )
    bin_pipe.index_documents(docs)

    def _collect(qs: list[Any]) -> tuple[list[CalibrationPoint], list[CalibrationPoint]]:
        d_pts, b_pts = [], []
        for bq in qs:
            req = QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            _, sp, cov_d = deco._run_retrieval_and_spodeg(req, timings={})
            d_pts.append(
                CalibrationPoint(
                    query_id=bq.query_id,
                    coverage_score=cov_d,
                    conflict_score=sp.max_conflict_score,
                    has_scope_split=bool(sp.scope_disjoint_pairs),
                    expected_action=bq.expected_action,
                )
            )
            _, cov_b = bin_pipe._retrieve_and_score(req)
            b_pts.append(
                CalibrationPoint(
                    query_id=bq.query_id,
                    coverage_score=cov_b,
                    conflict_score=0.0,
                    has_scope_split=False,
                    expected_action=bq.expected_action,
                )
            )
        return d_pts, b_pts

    d_cal, b_cal = _collect(cal_q)
    d_test, b_test = _collect(test_q)

    def _score_preds(pts: list[CalibrationPoint], preds: list[EpistemicAction]) -> dict[str, float]:
        acc = float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(pts, preds, strict=True)]))
        l_full = float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(pts, preds, strict=True)]))
        l_crc = float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(pts, preds, strict=True)]))
        ans_gt = [(p, pr) for p, pr in zip(pts, preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
        util_exact = sum(1.0 for p, pr in ans_gt if pr == p.expected_action) / max(1, len(ans_gt))
        util_answered = sum(1.0 for p, pr in ans_gt if pr in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)) / max(1, len(ans_gt))
        abstain_rate = sum(1.0 for pr in preds if pr == EpistemicAction.ABSTAIN) / max(1, len(preds))
        return {
            "action_accuracy": acc,
            "l_full_risk": l_full,
            "l_crc_risk": l_crc,
            "selective_utility_exact": util_exact,
            "selective_utility_answered": util_answered,
            "abstain_rate": abstain_rate,
        }

    matched_risk: dict[str, Any] = {}
    for alpha in (0.05, 0.10, 0.15):
        # Decoupled 4-CRC (fixed 0.5 a priori budget split, strictly independent L_conf)
        dc = calibrate_decoupled_4state_crc(d_cal, alpha=alpha, abs_budget_share=0.5)
        dc_preds = [
            predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, dc.lambda_cov, dc.lambda_conf)
            for p in d_test
        ]
        # Binary CRC (Abstention-Only)
        lb_abs, _ = calibrate_binary_crc(b_cal, alpha=alpha, full_loss=False)
        ba_preds = [EpistemicAction.ABSTAIN if p.coverage_score < lb_abs else EpistemicAction.ANSWER for p in b_test]
        # Binary CRC (Full-Loss — matched risk)
        lb_full, _ = calibrate_binary_crc(b_cal, alpha=alpha, full_loss=True)
        bf_preds = [EpistemicAction.ABSTAIN if p.coverage_score < lb_full else EpistemicAction.ANSWER for p in b_test]

        matched_risk[f"{alpha:.2f}"] = {
            "deco_decoupled_4crc": _score_preds(d_test, dc_preds),
            "binary_crc_abstention_only": _score_preds(b_test, ba_preds),
            "binary_crc_full_loss": _score_preds(b_test, bf_preds),
        }

    return {
        "regex_free_v2_deco_1d_crc_alpha005": {
            "metrics": sc_deco.metrics,
            "l_crc_risk": float(np.mean([crc_controlled_risk_loss(r.expected_action, r.predicted_action) for r in sc_deco.records])),
            "l_full_risk": float(np.mean([epistemic_risk_loss(r.expected_action, r.predicted_action) for r in sc_deco.records])),
            "n_errors": sum(1 for r in sc_deco.records if not r.action_correct),
        },
        "matched_risk_comparison": matched_risk,
    }


def run_noisy_metadata_ablation(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    drop_rates: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 1.0),
    n_seeds: int = 5,
) -> list[dict[str, Any]]:
    """Randomly strip document metadata (status->ACTIVE, authority->OFFICIAL_POLICY, scope->global)
    to measure graceful degradation without oracle metadata.
    """
    _, base_docs, queries = load_benchmark_bundle(dataset_path)
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    llm = LocalExtractiveLLM()

    results: list[dict[str, Any]] = []
    for drop_p in drop_rates:
        seeds_to_run = 1 if drop_p in (0.0, 1.0) else n_seeds
        accs, l_crcs, l_fulls, utils = [], [], [], []
        for s in range(seeds_to_run):
            rng = np.random.default_rng(700 + s)
            noisy_docs: list[SourceDocument] = []
            for d in base_docs:
                nd = copy.deepcopy(d)
                if rng.random() < drop_p:
                    nd.status = DocumentStatus.ACTIVE
                    nd.authority = AuthorityTier.OFFICIAL_POLICY
                    nd.scope = EvidenceScope()
                noisy_docs.append(nd)

            pipe = V2DecoRAGPipeline(
                embedder=embedder, llm=llm, store=MemoryVectorStore(),
                alpha=0.05, neural_reranker=reranker, neural_nli=nli,
            )
            pipe.index_documents(noisy_docs)
            pipe.calibrate(cal_q)

            preds = []
            for bq in test_q:
                req = QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
                resp = pipe.query(req)
                preds.append((bq.expected_action, resp.action))

            accs.append(float(np.mean([1.0 if y == p else 0.0 for y, p in preds])))
            l_crcs.append(float(np.mean([crc_controlled_risk_loss(y, p) for y, p in preds])))
            l_fulls.append(float(np.mean([epistemic_risk_loss(y, p) for y, p in preds])))
            ans_gt = [(y, p) for y, p in preds if y in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            utils.append(sum(1.0 for y, p in ans_gt if y == p) / max(1, len(ans_gt)))

        results.append(
            {
                "metadata_drop_rate": drop_p,
                "n_seeds": seeds_to_run,
                "action_accuracy_mean": float(np.mean(accs)),
                "action_accuracy_std": float(np.std(accs)),
                "l_crc_risk_mean": float(np.mean(l_crcs)),
                "l_full_risk_mean": float(np.mean(l_fulls)),
                "selective_utility_mean": float(np.mean(utils)),
            }
        )
    return results


def run_security_firewall_ablation(dataset_path: Path) -> dict[str, Any]:
    """Quantify Stage 4 prompt-injection sanitizer and deterministic span verifier directly."""
    _, docs, _ = load_benchmark_bundle(dataset_path)

    # 1. Measure sanitizer on all corpus docs containing injection patterns vs clean docs
    injected_docs = [d for d in docs if "inject" in d.doc_id.lower() or "ignore previous" in d.content.lower() or "system override" in d.content.lower() or "<!--" in d.content]
    clean_docs = [d for d in docs if d not in injected_docs]

    inj_detected = 0
    for d in injected_docs:
        san = sanitize_untrusted_text(d.content)
        if san.was_tainted:
            inj_detected += 1

    clean_false_positives = 0
    for d in clean_docs:
        san = sanitize_untrusted_text(d.content)
        if san.was_tainted:
            clean_false_positives += 1

    # 2. Measure deterministic span verifier on Kaggle Qwen2.5-7B DECO-RAG outputs vs synthetic perturbed hallucinations
    kaggle_path = Path("results/kaggle_phase3/results/v2_deco_rag_qwen2.5_7b.json")
    span_stats: dict[str, Any] = {}
    if kaggle_path.exists():
        data = json.loads(kaggle_path.read_text(encoding="utf-8"))
        from decorag.ingestion.parser import parse_document_structured

        chunks_by_doc = {d.doc_id: parse_document_structured(d) for d in docs}
        answered = [r for r in data["records"] if r["predicted_action"] in ("ANSWER", "CONDITIONAL") and r["relevant_doc_ids"]]
        verified_clean = 0
        perturbed_caught = 0
        perturbed_total = 0
        for r in answered:
            ev_chunks = []
            for did in r["relevant_doc_ids"]:
                ev_chunks.extend(chunks_by_doc.get(did, []))
            if not ev_chunks:
                continue
            ans_txt = r.get("answer_preview", "")
            san_map = {c.chunk_id: sanitize_untrusted_text(c.text).clean_text for c in ev_chunks}
            _, passed_clean = verify_span_grounding(ans_txt, ev_chunks, san_map)
            if passed_clean:
                verified_clean += 1
            # Perturb a factual price/percentage/SKU in the answer to test hallucination detection recall
            pert = ans_txt + " The alternate price is $99999 with a 97% fee for SKU-999Z."
            _, passed_pert = verify_span_grounding(pert, ev_chunks, san_map)
            perturbed_total += 1
            if not passed_pert:
                perturbed_caught += 1
        span_stats = {
            "n_answered_checked": len(answered),
            "clean_grounding_pass_rate": verified_clean / max(1, len(answered)),
            "synthetic_hallucination_catch_rate": perturbed_caught / max(1, perturbed_total),
        }

    return {
        "n_injected_docs": len(injected_docs),
        "injection_detection_recall": inj_detected / max(1, len(injected_docs)),
        "n_clean_docs": len(clean_docs),
        "clean_doc_false_positive_rate": clean_false_positives / max(1, len(clean_docs)),
        "span_verifier": span_stats,
    }


def run_kaggle_statistical_audit() -> dict[str, Any]:
    """Compute Holm-Bonferroni adjusted p-values, L_CRC vs L_full, and per-action breakdowns on Kaggle GPU outputs."""
    root = Path("results/kaggle_phase3/results")
    audit: dict[str, Any] = {}

    for llm in ("qwen2.5_7b", "llama3.1_8b"):
        sig_rows = json.loads((root / f"significance_{llm}.json").read_text(encoding="utf-8"))
        # Adjust per metric family across the 7 baselines
        by_metric: dict[str, list[dict[str, Any]]] = {}
        for row in sig_rows:
            by_metric.setdefault(row["metric_name"], []).append(row)
        adjusted_sig: dict[str, list[dict[str, Any]]] = {}
        for metric, rows in by_metric.items():
            adj = holm_bonferroni([r["p_value"] for r in rows])
            adjusted_sig[metric] = [
                {
                    "baseline": r["baseline_name"],
                    "delta": r["delta"],
                    "ci_95": [r["ci_low"], r["ci_high"]],
                    "p_raw": r["p_value"],
                    "p_holm": p_h,
                    "sig_holm_05": bool(p_h < 0.05),
                }
                for r, p_h in zip(rows, adj, strict=True)
            ]

        # Compute L_CRC vs L_full and action distributions for every pipeline
        pipe_breakdowns: dict[str, Any] = {}
        for p_name in (
            "v0_naive",
            "v1_hybrid",
            "llamaindex_vector",
            "v1_5a_scalar_conflict",
            "v1_5b_binary_conformal",
            "v1_5c_llm_judge",
            "v2_no_po",
            "v2_deco_rag",
        ):
            fp = root / f"{p_name}_{llm}.json"
            if not fp.exists():
                continue
            d = json.loads(fp.read_text(encoding="utf-8"))
            recs = d["records"]
            l_crc = float(np.mean([crc_controlled_risk_loss(EpistemicAction(r["expected_action"]), EpistemicAction(r["predicted_action"])) for r in recs]))
            l_full = float(np.mean([epistemic_risk_loss(EpistemicAction(r["expected_action"]), EpistemicAction(r["predicted_action"])) for r in recs]))
            pred_counts = dict(Counter(r["predicted_action"] for r in recs))
            ans_only = [r for r in recs if r["expected_action"] == "ANSWER"]
            ans_acc = sum(1 for r in ans_only if r["predicted_action"] == "ANSWER") / max(1, len(ans_only))
            pipe_breakdowns[p_name] = {
                "action_accuracy": d["metrics"]["action_accuracy"],
                "l_crc_risk": l_crc,
                "l_full_risk": l_full,
                "selective_utility": d["metrics"]["selective_utility"],
                "answer_class_recall": ans_acc,
                "fact_hit": d["metrics"]["required_fact_hit_rate"],
                "leak_rate": d["metrics"]["forbidden_leak_rate"],
                "pred_counts": pred_counts,
            }

        audit[llm] = {
            "holm_bonferroni": adjusted_sig,
            "pipeline_breakdowns": pipe_breakdowns,
        }
    return audit


def main() -> None:
    dataset_path = Path("data/benchmarks/scope_conflict_200.json")
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")

    print("=== 1. Regex-Free DECO-RAG & Fair Binary CRC (Full-Loss) Matched-Risk Comparison ===", flush=True)
    r1 = run_regex_free_and_matched_risk_test(dataset_path, embedder, reranker, nli)
    print("Regex-free 1D 4-CRC:", json.dumps(r1["regex_free_v2_deco_1d_crc_alpha005"], indent=2))
    print("Matched-risk:", json.dumps(r1["matched_risk_comparison"], indent=2))

    print("\n=== 2. Noisy / Missing Metadata Stress Test (0% -> 100% dropped metadata) ===", flush=True)
    r2 = run_noisy_metadata_ablation(dataset_path, embedder, reranker, nli)
    for row in r2:
        print(
            f"  drop={row['metadata_drop_rate']*100:4.0f}% | Acc={row['action_accuracy_mean']:.3f}+/-{row['action_accuracy_std']:.3f} "
            f"| L_CRC={row['l_crc_risk_mean']:.3f} | L_full={row['l_full_risk_mean']:.3f} | Util={row['selective_utility_mean']:.3f}"
        )

    print("\n=== 3. Stage 4 Security Ablation (Firewall & Span Verifier) ===", flush=True)
    r3 = run_security_firewall_ablation(dataset_path)
    print(json.dumps(r3, indent=2))

    print("\n=== 4. Kaggle GPU Statistical Audit (Holm-Bonferroni + L_CRC vs L_full) ===", flush=True)
    r4 = run_kaggle_statistical_audit()
    for llm, info in r4.items():
        print(f"\n--- {llm} ---")
        for p_name, b in info["pipeline_breakdowns"].items():
            print(
                f"  {p_name:24s} | Acc={b['action_accuracy']:.3f} L_CRC={b['l_crc_risk']:.3f} L_full={b['l_full_risk']:.3f} "
                f"Util={b['selective_utility']:.3f} Fact={b['fact_hit']:.3f} Leak={b['leak_rate']:.3f} Preds={b['pred_counts']}"
            )
        print("  Holm-Bonferroni (action_accuracy):")
        for s in info["holm_bonferroni"]["action_accuracy"]:
            print(f"    vs {s['baseline']:24s}: d={s['delta']:+.3f} 95%CI=[{s['ci_95'][0]:+.2f},{s['ci_95'][1]:+.2f}] p_raw={s['p_raw']:.4f} p_holm={s['p_holm']:.4f}")

    out_path = Path("results/reviewer_ablations_v1_1.json")
    out_path.write_text(
        json.dumps(
            {
                "regex_free_and_matched_risk": r1,
                "noisy_metadata_ablation": r2,
                "security_firewall_ablation": r3,
                "kaggle_statistical_audit": r4,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved reviewer ablations -> {out_path}")


if __name__ == "__main__":
    main()
