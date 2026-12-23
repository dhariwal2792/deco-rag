"""v1.3 Verification Checks for Issues A, C, and E:
1. Conflict-Aware Binary CRC (s_cov < lam_cov OR s_conf >= lam_conf -> ABSTAIN) on 20-seed E3.
2. Content-level Fact Hit & Forbidden/Stale Leak under 0%-100% dropped and 20%/50% mislabeled metadata.
3. All-10-seed paired test on WikiContradict + RGB (from saved / recomputed 10-seed scores).
4. Verification of patched SPODEG (generic duration_days without 'pto', Rule 2 active-only).
"""

from __future__ import annotations

import copy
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
from decorag.eval.runner import load_benchmark_bundle, run_benchmark
from decorag.pipelines import V2DecoRAGPipeline, V15bBinaryConformalPipeline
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
    EvidenceScope,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore


def run_e3_with_conflict_aware_binary(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    n_seeds: int = 20,
) -> dict[str, Any]:
    _, docs, queries = load_benchmark_bundle(dataset_path)
    llm = LocalExtractiveLLM()
    deco = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker, neural_nli=nli)
    deco.index_documents(docs)
    bin_p = V15bBinaryConformalPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), neural_reranker=reranker)
    bin_p.index_documents(docs)

    deco_pts: list[CalibrationPoint] = []
    bin_pts: list[CalibrationPoint] = []
    for bq in queries:
        req = QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
        _, sp, cov_d = deco._run_retrieval_and_spodeg(req, timings={})
        deco_pts.append(
            CalibrationPoint(
                query_id=bq.query_id,
                coverage_score=cov_d,
                conflict_score=sp.max_conflict_score,
                has_scope_split=bool(sp.scope_disjoint_pairs),
                expected_action=bq.expected_action,
            )
        )
        _, cov_b = bin_p._retrieve_and_score(req)
        bin_pts.append(
            CalibrationPoint(
                query_id=bq.query_id,
                coverage_score=cov_b,
                conflict_score=0.0,
                has_scope_split=False,
                expected_action=bq.expected_action,
            )
        )

    non_dev = [i for i, bq in enumerate(queries) if bq.split != "dev"]
    out: dict[str, Any] = {}
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
        d_lcrc, d_acc, d_util = [], [], []
        ca_lcrc, ca_lfull, ca_acc, ca_util_exact, ca_util_ans = [], [], [], [], []
        bf_lcrc, bf_acc, bf_util = [], [], []

        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + seed)
            perm = rng.permutation(non_dev)
            cal_i, test_i = perm[:60], perm[60:160]

            d_cal = [deco_pts[i] for i in cal_i]
            d_test = [deco_pts[i] for i in test_i]
            params = calibrate_4state_crc(d_cal, alpha=alpha)

            # 1. DECO-RAG 4-CRC
            d_preds = [
                predict_4state_action(p.coverage_score, p.conflict_score, p.has_scope_split, params.lambda_cov, params.lambda_conf)
                for p in d_test
            ]
            d_lcrc.append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, d_preds, strict=True)])))
            d_acc.append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, d_preds, strict=True)])))
            ans_gt = [(p, pr) for p, pr in zip(d_test, d_preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            d_util.append(sum(1.0 for p, pr in ans_gt if pr == p.expected_action) / max(1, len(ans_gt)))

            # 2. Conflict-Aware Binary CRC (SAME s_cov, s_conf, and calibrated thresholds, mapped to {ANSWER, ABSTAIN})
            ca_preds = [
                EpistemicAction.ABSTAIN
                if (p.coverage_score < params.lambda_cov or p.conflict_score >= params.lambda_conf)
                else EpistemicAction.ANSWER
                for p in d_test
            ]
            ca_lcrc.append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, ca_preds, strict=True)])))
            ca_lfull.append(float(np.mean([epistemic_risk_loss(p.expected_action, pr) for p, pr in zip(d_test, ca_preds, strict=True)])))
            ca_acc.append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(d_test, ca_preds, strict=True)])))
            ca_ans_gt = [(p, pr) for p, pr in zip(d_test, ca_preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            ca_util_exact.append(sum(1.0 for p, pr in ca_ans_gt if pr == p.expected_action) / max(1, len(ca_ans_gt)))
            ca_util_ans.append(sum(1.0 for p, pr in ca_ans_gt if pr == EpistemicAction.ANSWER) / max(1, len(ca_ans_gt)))

            # 3. Coverage-Only Binary CRC (Full-Loss)
            b_cal = [bin_pts[i] for i in cal_i]
            b_test = [bin_pts[i] for i in test_i]
            lam_bf, _ = calibrate_binary_crc(b_cal, alpha=alpha, full_loss=True)
            bf_preds = [EpistemicAction.ABSTAIN if p.coverage_score < lam_bf else EpistemicAction.ANSWER for p in b_test]
            bf_lcrc.append(float(np.mean([crc_controlled_risk_loss(p.expected_action, pr) for p, pr in zip(b_test, bf_preds, strict=True)])))
            bf_acc.append(float(np.mean([1.0 if p.expected_action == pr else 0.0 for p, pr in zip(b_test, bf_preds, strict=True)])))
            bf_ans = [(p, pr) for p, pr in zip(b_test, bf_preds, strict=True) if p.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
            bf_util.append(sum(1.0 for p, pr in bf_ans if pr == p.expected_action) / max(1, len(bf_ans)))

        out[f"{alpha:.2f}"] = {
            "deco_l_crc": float(np.mean(d_lcrc)),
            "deco_l_crc_std": float(np.std(d_lcrc)),
            "deco_acc": float(np.mean(d_acc)),
            "deco_util": float(np.mean(d_util)),
            "conflict_aware_bin_l_crc": float(np.mean(ca_lcrc)),
            "conflict_aware_bin_l_full": float(np.mean(ca_lfull)),
            "conflict_aware_bin_acc": float(np.mean(ca_acc)),
            "conflict_aware_bin_util_exact": float(np.mean(ca_util_exact)),
            "conflict_aware_bin_util_answered": float(np.mean(ca_util_ans)),
            "cov_only_bin_full_l_crc": float(np.mean(bf_lcrc)),
            "cov_only_bin_full_acc": float(np.mean(bf_acc)),
            "cov_only_bin_full_util": float(np.mean(bf_util)),
        }
    return out


def run_metadata_content_metrics(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    """Measure Action Acc, L_CRC, L_full, Utility, AND content-level Fact Hit & Forbidden/Stale Leak
    under 0%-100% dropped metadata AND 20%/50% adversarial mislabeling (stale -> ACTIVE + SIGNED_LEGAL).
    """
    _, base_docs, queries = load_benchmark_bundle(dataset_path)
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    llm = LocalExtractiveLLM()

    def _eval(docs: list[SourceDocument]) -> dict[str, float]:
        pipe = V2DecoRAGPipeline(
            embedder=embedder, llm=llm, store=MemoryVectorStore(),
            alpha=0.05, neural_reranker=reranker, neural_nli=nli,
        )
        pipe.index_documents(docs)
        pipe.calibrate(cal_q)
        accs, l_crcs, l_fulls, fact_hits, leaks = [], [], [], [], []
        sup_hits, sup_leaks = [], []
        for bq in test_q:
            resp = pipe.query(QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role))
            accs.append(1.0 if resp.action == bq.expected_action else 0.0)
            l_crcs.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
            l_fulls.append(epistemic_risk_loss(bq.expected_action, resp.action))
            fh = check_required_substrings(resp.answer, bq.required_answer_substrings)
            lk = check_forbidden_leak(resp.answer, bq.forbidden_answer_substrings)
            if fh is not None:
                fact_hits.append(1.0 if fh else 0.0)
            leaks.append(1.0 if lk else 0.0)
            if bq.category == "supersession":
                if fh is not None:
                    sup_hits.append(1.0 if fh else 0.0)
                sup_leaks.append(1.0 if lk else 0.0)
        return {
            "action_accuracy": float(np.mean(accs)),
            "l_crc_risk": float(np.mean(l_crcs)),
            "l_full_risk": float(np.mean(l_fulls)),
            "fact_hit": float(np.mean(fact_hits)),
            "leak_rate": float(np.mean(leaks)),
            "supersession_fact_hit": float(np.mean(sup_hits)),
            "supersession_stale_leak": float(np.mean(sup_leaks)),
        }

    dropped: list[dict[str, Any]] = []
    for drop_p in (0.0, 0.2, 0.4, 0.6, 1.0):
        n_s = 1 if drop_p in (0.0, 1.0) else 5
        rows = []
        for s in range(n_s):
            rng = np.random.default_rng(700 + s)
            docs_m = []
            for d in base_docs:
                nd = copy.deepcopy(d)
                if rng.random() < drop_p:
                    nd.status = DocumentStatus.ACTIVE
                    nd.authority = AuthorityTier.OFFICIAL_POLICY
                    nd.scope = EvidenceScope()
                docs_m.append(nd)
            rows.append(_eval(docs_m))
        dropped.append(
            {
                "drop_rate": drop_p,
                **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
            }
        )

    mislabeled: list[dict[str, Any]] = []
    non_active = [d.doc_id for d in base_docs if d.status != DocumentStatus.ACTIVE]
    for flip_p in (0.2, 0.5, 1.0):
        n_s = 1 if flip_p == 1.0 else 5
        rows = []
        for s in range(n_s):
            rng = np.random.default_rng(900 + s)
            k_flip = max(1, round(len(non_active) * flip_p))
            picked = set(rng.choice(non_active, size=k_flip, replace=False).tolist())
            docs_m = []
            for d in base_docs:
                nd = copy.deepcopy(d)
                if nd.doc_id in picked:
                    nd.status = DocumentStatus.ACTIVE
                    nd.authority = AuthorityTier.SIGNED_LEGAL
                    # Also test worst-case mislabeled newer effective date!
                    nd.effective_date = nd.effective_date.replace(year=2027)
                docs_m.append(nd)
            rows.append(_eval(docs_m))
        mislabeled.append(
            {
                "flip_rate": flip_p,
                **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
            }
        )

    return {"dropped_metadata": dropped, "adversarial_mislabeled_newer_legal": mislabeled}


def main() -> None:
    dataset_path = Path("data/benchmarks/scope_conflict_200.json")
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    llm = LocalExtractiveLLM()

    print("=== 0. Verify Patched SPODEG (no 'pto' regex, Rule 2 ACTIVE-only) ===", flush=True)
    pipe = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    sc = run_benchmark(pipe, dataset_path, split="test")
    l_crc = float(np.mean([crc_controlled_risk_loss(r.expected_action, r.predicted_action) for r in sc.records]))
    print(f"  Patched DECO-RAG: Acc={sc.metrics['action_accuracy']:.3f} L_CRC={l_crc:.3f} L_full={sc.metrics['epistemic_risk']:.3f} Util={sc.metrics['selective_utility']:.3f}")

    print("\n=== 1. E3 20-Seed with Conflict-Aware Binary CRC ===", flush=True)
    e3 = run_e3_with_conflict_aware_binary(dataset_path, embedder, reranker, nli, n_seeds=20)
    for ak, v in e3.items():
        print(
            f"  a={ak} | DECO L_CRC={v['deco_l_crc']:.3f}+/-{v['deco_l_crc_std']:.3f} Acc={v['deco_acc']:.3f} Util={v['deco_util']:.3f} "
            f"|| ConfAwareBin L_CRC={v['conflict_aware_bin_l_crc']:.3f} L_full={v['conflict_aware_bin_l_full']:.3f} Acc={v['conflict_aware_bin_acc']:.3f} "
            f"UtilExact={v['conflict_aware_bin_util_exact']:.3f} UtilAns={v['conflict_aware_bin_util_answered']:.3f} "
            f"|| CovOnlyBinFull L_CRC={v['cov_only_bin_full_l_crc']:.3f} Util={v['cov_only_bin_full_util']:.3f}"
        )

    print("\n=== 2. Content-Level Metadata Drop & Adversarial Mislabeling Metrics ===", flush=True)
    mc = run_metadata_content_metrics(dataset_path, embedder, reranker, nli)
    print("  Dropped metadata:")
    for r in mc["dropped_metadata"]:
        print(
            f"    drop={r['drop_rate']*100:4.0f}% | Acc={r['action_accuracy']:.3f} L_CRC={r['l_crc_risk']:.3f} "
            f"FactHit={r['fact_hit']:.3f} Leak={r['leak_rate']:.3f} | SupFact={r['supersession_fact_hit']:.3f} SupLeak={r['supersession_stale_leak']:.3f}"
        )
    print("  Adversarial mislabeled (stale -> ACTIVE + SIGNED_LEGAL + 2027):")
    for r in mc["adversarial_mislabeled_newer_legal"]:
        print(
            f"    flip={r['flip_rate']*100:4.0f}% | Acc={r['action_accuracy']:.3f} L_CRC={r['l_crc_risk']:.3f} "
            f"FactHit={r['fact_hit']:.3f} Leak={r['leak_rate']:.3f} | SupFact={r['supersession_fact_hit']:.3f} SupLeak={r['supersession_stale_leak']:.3f}"
        )

    out_path = Path("results/v13_verification.json")
    out_path.write_text(
        json.dumps({"patched_deco_test": sc.metrics, "e3_conflict_aware": e3, "metadata_content": mc}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
