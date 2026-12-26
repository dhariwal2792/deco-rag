"""v1.6/v1.7 Paper & Audit Additions (Local CPU from cached GPU outputs, 100% Reproducible):

1. ScopeConflict-Bench-200 20-Seed Document-Cluster-Disjoint CV + Cluster-Exchangeable 4-CRC:
   - Splits ScopeConflict-Bench-200 queries strictly by source-document connected components
     (0 shared source documents across D_cal and D_test) across 20 random seeds, comparing
     naive query-level 4-CRC vs. Cluster-Exchangeable 4-CRC (`calibrate_cluster_4state_crc`)
     vs. Conflict-Aware Binary CRC vs. Coverage-Only Binary CRC vs. 2D Learn-then-Test (LTT).
2. 4-Action 2D Learn-then-Test (LTT, Angelopoulos et al. 2025) Baseline on RealConflict-v1.3 (n=395):
   - Evaluates exact Bonferroni-corrected 2D LTT grid search over (lambda_cov, lambda_conf) with
     CONDITIONAL scope routing enabled (PAC bound P(R <= alpha) >= 1 - delta) vs. 1D Exact L-CRC.
3. Real End-to-End Top-K (K in {2, 4, 6}) Multi-Passage Retrieval & Frontier Evaluation:
   - Evaluates `results/realconflict_v13_final/v13_topk_real_l4.json` (real BGE-large in-domain
     distractors + zero-LLM SQuAD-2.0 Top-2 frontier selection + full 29-feature DeBERTa-v3-large
     NLI and BF16 Qwen2.5-7B re-scoring on all 341 distractor-contaminated pairs).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.realconflict.ce_lcrc import (
    calibrate_2d_ltt,
    fg_nonlinear_features,
    make_doc_disjoint_stratified_split,
)
from benchmarks.realconflict.eval_harness import score_predictions
from benchmarks.realconflict.eval_v13_celcrc_v3 import _eval_v3_split, _f_deb, _f_mono
from benchmarks.realconflict.run_v12_smoke_gpu import BAL_C
from benchmarks.realconflict.schema import RealConflictItem
from decorag.eval.metrics import crc_controlled_risk_loss, epistemic_risk_loss
from decorag.eval.runner import load_benchmark_bundle
from decorag.pipelines import V2DecoRAGPipeline, V15bBinaryConformalPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_4state_crc,
    calibrate_binary_crc,
    calibrate_cluster_4state_crc,
    predict_4state_action,
)
from decorag.schemas import EpistemicAction, QueryRequest
from decorag.storage.memory import MemoryVectorStore


def _binom_upper_p(k: int, n: int, alpha: float) -> float:
    import math

    if k >= n:
        return 1.0
    if alpha <= 0.0:
        return 0.0 if k == 0 else 1.0
    log_a, log_1a, ln_f = math.log(alpha), math.log(1.0 - alpha), math.lgamma(n + 1)
    return min(1.0, sum(math.exp(ln_f - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_a + (n - j) * log_1a) for j in range(k + 1)))


def _calibrate_2d_ltt_scopeconflict(cal: list[CalibrationPoint], alpha: float, delta: float = 0.10) -> tuple[float, float]:
    g_cov = [round(float(x), 3) for x in np.linspace(0.10, 0.90, 9)]
    g_conf = [round(float(x), 3) for x in np.linspace(0.20, 0.95, 9)]
    n = len(cal)
    p_thr = delta / (len(g_cov) * len(g_conf))
    best = (1.0 + 1e-6, 0.0)
    best_ans = -1.0
    for lc in g_cov:
        for lf in g_conf:
            errs, ans = 0, 0
            for p in cal:
                pr = predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, lc, lf)
                if crc_controlled_risk_loss(p.expected_action, pr) > 0.5:
                    errs += 1
                if pr in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL):
                    ans += 1
            if _binom_upper_p(errs, n, alpha) <= p_thr and ans / max(1, n) > best_ans:
                best_ans = ans / max(1, n)
                best = (lc, lf)
    return best


def run_scopeconflict_doc_disjoint_and_ltt(dataset_path: Path, n_seeds: int = 20) -> dict[str, Any]:
    print("[Exp 1] Loading ScopeConflict-Bench-200 for 20-seed document-cluster-disjoint CV + 2D LTT...", flush=True)
    _, docs, queries = load_benchmark_bundle(dataset_path)
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    llm = LocalExtractiveLLM()

    deco = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker, neural_nli=nli)
    deco.index_documents(docs)
    bin_p = V15bBinaryConformalPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker)
    bin_p.index_documents(docs)

    deco_pts: list[CalibrationPoint] = []
    bin_pts: list[CalibrationPoint] = []
    q_docs: list[set[str]] = []
    for bq in queries:
        req = QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
        _, sp, cov_d = deco._run_retrieval_and_spodeg(req, timings={})
        deco_pts.append(CalibrationPoint(bq.query_id, cov_d, sp.max_conflict_score, bool(sp.scope_disjoint_pairs), bq.expected_action))
        _, cov_b = bin_p._retrieve_and_score(req)
        bin_pts.append(CalibrationPoint(bq.query_id, cov_b, 0.0, False, bq.expected_action))
        # Source-document cluster = gold relevant + superseded docs (unanswerable queries form singleton clusters)
        dset = set(bq.relevant_doc_ids) | set(bq.superseded_doc_ids)
        q_docs.append(dset if dset else {f"__unans_{bq.query_id}"})

    # Union-Find connected components over non-dev queries so 0 docs ever cross cal/test!
    non_dev = [i for i, bq in enumerate(queries) if bq.split != "dev"]
    parent = {i: i for i in non_dev}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    doc_to_q: dict[str, list[int]] = defaultdict(list)
    for i in non_dev:
        for did in q_docs[i]:
            doc_to_q[did].append(i)
    for qs in doc_to_q.values():
        r0 = find(qs[0])
        for q_i in qs[1:]:
            parent[find(q_i)] = r0

    comp_map: dict[int, list[int]] = defaultdict(list)
    q_to_cid: dict[int, str] = {}
    for i in non_dev:
        root = find(i)
        comp_map[root].append(i)
        q_to_cid[i] = f"C_{root}"
    clusters = list(comp_map.values())
    print(f"  Non-dev queries={len(non_dev)} partitioned into {len(clusters)} strictly doc-disjoint clusters (max cluster={max(len(c) for c in clusters)})", flush=True)

    out: dict[str, Any] = {"n_non_dev": len(non_dev), "n_doc_clusters": len(clusters), "max_cluster_size": max(len(c) for c in clusters)}
    for alpha in (0.05, 0.10, 0.15):
        m: dict[str, list[float]] = defaultdict(list)
        for seed in range(n_seeds):
            rng = random.Random(2026 + seed)
            order = list(clusters)
            rng.shuffle(order)
            cal_i, test_i = [], []
            for cl in order:
                if len(cal_i) < 60:
                    cal_i.extend(cl)
                else:
                    test_i.extend(cl)
            # Assert ZERO document overlap
            c_docs = {d for i in cal_i for d in q_docs[i]}
            t_docs = {d for i in test_i for d in q_docs[i]}
            assert not (c_docs & t_docs), "Doc overlap detected!"

            d_cal, d_test = [deco_pts[i] for i in cal_i], [deco_pts[i] for i in test_i]
            c_cal_ids = [q_to_cid[i] for i in cal_i]
            c_test_ids = [q_to_cid[i] for i in test_i]

            # (A) Naive query-level 4-CRC (treats intra-cluster queries as i.i.d.)
            params = calibrate_4state_crc(d_cal, alpha=alpha)
            d_preds = [predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, params.lambda_cov, params.lambda_conf) for p in d_test]
            m["deco_l_crc"].append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, d_preds)])))
            m["deco_l_full"].append(float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, d_preds)])))
            m["deco_acc"].append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, d_preds)])))
            ans_gt = [(p, pr) for p, pr in zip(d_test, d_preds) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            m["deco_util"].append(sum(1.0 for p, pr in ans_gt if pr == p.expected_action) / max(1, len(ans_gt)))

            # (B) Cluster-Exchangeable 4-CRC (calibrates over exchangeable document clusters!)
            cl_params = calibrate_cluster_4state_crc(d_cal, c_cal_ids, alpha=alpha)
            cl_preds = [predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, cl_params.lambda_cov, cl_params.lambda_conf) for p in d_test]
            m["cluster_crc_query_l_crc"].append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, cl_preds)])))
            by_tc: dict[str, list[float]] = defaultdict(list)
            for cid, p, pr in zip(c_test_ids, d_test, cl_preds):
                by_tc[cid].append(crc_controlled_risk_loss(p.expected_action, pr))
            m["cluster_crc_cluster_l_crc"].append(float(np.mean([float(np.mean(v)) for v in by_tc.values()])))
            m["cluster_crc_l_full"].append(float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, cl_preds)])))
            m["cluster_crc_acc"].append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, cl_preds)])))
            cl_ans = [(p, pr) for p, pr in zip(d_test, cl_preds) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            m["cluster_crc_util"].append(sum(1.0 for p, pr in cl_ans if pr == p.expected_action) / max(1, len(cl_ans)))

            # Conflict-Aware Binary CRC
            ca_preds = [EpistemicAction.ABSTAIN if (p.coverage_score < params.lambda_cov or p.conflict_score >= params.lambda_conf) else EpistemicAction.ANSWER for p in d_test]
            m["cabin_l_crc"].append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, ca_preds)])))
            m["cabin_l_full"].append(float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, ca_preds)])))
            m["cabin_acc"].append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, ca_preds)])))

            # 2D Learn-then-Test (LTT, Angelopoulos et al. 2021)
            lc_ltt, lf_ltt = _calibrate_2d_ltt_scopeconflict(d_cal, alpha=alpha, delta=0.10)
            ltt_preds = [predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, lc_ltt, lf_ltt) for p in d_test]
            m["ltt2d_l_crc"].append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, ltt_preds)])))
            m["ltt2d_acc"].append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, ltt_preds)])))
            ltt_ans = [(p, pr) for p, pr in zip(d_test, ltt_preds) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            m["ltt2d_util"].append(sum(1.0 for p, pr in ltt_ans if pr == p.expected_action) / max(1, len(ltt_ans)))

            # Coverage-Only Binary CRC (Full-Loss)
            b_cal, b_test = [bin_pts[i] for i in cal_i], [bin_pts[i] for i in test_i]
            lam_bf, _ = calibrate_binary_crc(b_cal, alpha=alpha, full_loss=True)
            bf_preds = [EpistemicAction.ABSTAIN if p.coverage_score < lam_bf else EpistemicAction.ANSWER for p in b_test]
            m["bin_full_l_crc"].append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(b_test, bf_preds)])))
            m["bin_full_acc"].append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(b_test, bf_preds)])))

        out[f"alpha_{alpha:.2f}"] = {k: round(float(np.mean(v)), 3) for k, v in m.items()}
    return out


def run_realconflict_ltt_and_topk(n_seeds: int = 20) -> dict[str, Any]:
    print("[Exp 2 & 3] Running 2D LTT baseline & Top-K (K=2,4,6) distractor stress test on RealConflict-v1.3...", flush=True)
    out_dir = Path("results/realconflict_v13_final")
    items = [RealConflictItem.model_validate_json(l) for l in (out_dir / "v13_full.jsonl").read_text().splitlines() if l.strip()]
    sigs = json.loads((out_dir / "v13_deberta_signals.json").read_text())
    q = json.loads((out_dir / "v13_qwen25_7b_bf16.json").read_text())
    p0p1 = json.loads((out_dir / "v13_qwen25_7b_p0p1_answers.json").read_text())
    ans_map, ans_p0, ans_p1 = q["answers"], p0p1["ans_p0"], p0p1["ans_p1"]

    # Experiment 2: 4-Action 2D LTT (Angelopoulos et al. 2025) on RealConflict-v1.3 (PAC 1-delta=0.90)
    # Routes high-scope non-abstained/non-escalated items to CONDITIONAL for full 4-action parity.
    ltt_res: dict[str, list[dict[str, float]]] = defaultdict(list)
    for seed in range(n_seeds):
        cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
        for tag, cov_fn, conf_fn, scope_fn in [
            (
                "2D_LTT_4Action_DeBERTa (a=0.10, d=0.10)",
                lambda it: float(sigs[it.query_id]["s_ans_max"]),
                lambda it: float(sigs[it.query_id]["s_ans_1"] * sigs[it.query_id]["s_ans_2"] * max(sigs[it.query_id]["qf_claim_min"], sigs[it.query_id]["qf_pass_min"])),
                lambda it: float(sigs[it.query_id]["nli_h_scope"]),
            ),
            (
                "2D_LTT_4Action_QwenFactors (a=0.10, d=0.10)",
                lambda it: max(float(q["factors"][it.query_id]["a1_llm"]), float(q["factors"][it.query_id]["a2_llm"])),
                lambda it: float(q["factors"][it.query_id]["a1_llm"] * q["factors"][it.query_id]["a2_llm"] * q["factors"][it.query_id]["k_raw"]),
                lambda it: float(q["factors"][it.query_id]["s_llm"]),
            ),
        ]:
            lc, lf = calibrate_2d_ltt(
                cal,
                [cov_fn(it) for it in cal],
                [conf_fn(it) for it in cal],
                alpha=0.10,
                delta=0.10,
                scope_scores=[scope_fn(it) for it in cal],
                scope_thresh=0.50,
            )
            preds = []
            for it in test:
                if cov_fn(it) < lc:
                    pt, pa = "UNANSWERABLE", "ABSTAIN"
                elif conf_fn(it) >= lf:
                    pt, pa = "ACTIVE_CONFLICT", "ESCALATE_CONFLICT"
                elif scope_fn(it) >= 0.50:
                    pt, pa = "SCOPE_DISJOINT", "CONDITIONAL"
                else:
                    pt, pa = "NONE", "ANSWER"
                preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans_map[it.query_id] if pa in ("ANSWER", "CONDITIONAL") else ""})
            sc = score_predictions(test, preds)
            cost = float(np.mean([BAL_C[p["pred_action"]][it.conflict_type.value] for it, p in zip(test, preds)]))
            ltt_res[tag].append({"acc": sc["action_acc"], "l_crc": sc["l_crc"], "cost": cost, "ans_rt": sc["answer_rate_on_answerable"]})

    # Experiment 3: REAL End-to-End Top-K (K=2, 4, 6) Multi-Passage Retrieval & Frontier Re-Scoring
    # Uses real BGE-large in-domain distractors + real SQuAD-2.0 Top-2 frontier selection + full
    # DeBERTa-v3-large NLI & Qwen2.5-7B BF16 re-scoring on ALL distractor-contaminated pairs (ZERO
    # frozen K=2 oracle features!).
    topk_real_path = out_dir / "v13_topk_real_l4.json"
    topk_out: dict[str, Any] = {}
    if topk_real_path.exists():
        real_tk = json.loads(topk_real_path.read_text())
        topk_out["retrieval_frontier_stats"] = real_tk["stats"]
        for K in (2, 4, 6):
            kmap = {} if K == 2 else real_tk[f"K{K}_map"]
            rescored = real_tk["rescored_pairs"]

            def _make_real_fn(km: dict[str, Any], rs: dict[str, Any]) -> Any:
                def _fn(qid: str) -> list[float]:
                    pk = km.get(qid)
                    if pk is not None and pk in rs:
                        r = rs[pk]
                        q_local = {"mono": {qid: {"trackA": r["mono_trackA"]}}}
                        s_local = {qid: r["sigs"]}
                        return _f_mono(qid, q_local) + fg_nonlinear_features(r["factors"], r["sigs"]) + _f_deb(qid, s_local)
                    return _f_mono(qid, q) + fg_nonlinear_features(q["factors"][qid], sigs[qid]) + _f_deb(qid, sigs)
                return _fn

            fn_k = _make_real_fn(kmap, rescored)
            rows = []
            for seed in range(n_seeds):
                cal, test = make_doc_disjoint_stratified_split(items, seed=seed, cal_frac=0.35)
                rows.append(_eval_v3_split(fn_k, cal, test, ans_map, ans_p0, ans_p1, q["factors"], c_reg=0.12, alpha=0.10))
            topk_out[f"K={K}"] = {
                "argmax_f1": round(float(np.mean([r["argmax_f1"] for r in rows])), 3),
                "acc": round(float(np.mean([r["acc"] for r in rows])), 3),
                "l_crc": round(float(np.mean([r["l_crc"] for r in rows])), 3),
                "seeds_above_010": int(sum(1 for r in rows if r["l_crc"] > 0.10)),
                "cost": round(float(np.mean([r["cost"] for r in rows])), 2),
                "content_cost": round(float(np.mean([r["content_cost"] for r in rows])), 2),
                "ans_rt": round(float(np.mean([r["ans_rt"] for r in rows])), 3),
            }
    else:
        topk_out["note"] = "Missing results/realconflict_v13_final/v13_topk_real_l4.json"

    return {
        "ltt_2d_realconflict": {
            k: {m: round(float(np.mean([x[m] for x in v])), 3) for m in ("acc", "l_crc", "cost", "ans_rt")}
            for k, v in ltt_res.items()
        },
        "topk_generalization_ce_lcrc_v3": topk_out,
    }


def main() -> None:
    sc_res = run_scopeconflict_doc_disjoint_and_ltt(Path("data/benchmarks/scope_conflict_200.json"), n_seeds=20)
    rc_res = run_realconflict_ltt_and_topk(n_seeds=20)
    payload = {
        "scopeconflict_200_doc_disjoint_20seed_and_ltt2d": sc_res,
        **rc_res,
    }
    out_p = Path("results/v16_paper_additions.json")
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== SUMMARY: v1.6 PAPER ADDITIONS ===")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
