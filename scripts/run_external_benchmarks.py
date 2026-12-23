"""External Public Benchmarks (E8a: AAAI 2024 RGB & E8b: NeurIPS 2024 IBM WikiContradict).

Tests DECO-RAG (Query-Focused Sentence-Pair NLI + Risk-Budgeted Decoupled 4-CRC on raw logits)
completely zero-shot on real public external datasets against Naive/LlamaIndex, Heuristic,
TRAQ Binary Conformal RAG, and Symbolic-only ablations.
"""

from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import epistemic_risk_loss
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_binary_crc,
    calibrate_decoupled_4state_crc,
    predict_4state_action,
)
from decorag.reasoning.spodeg import compute_rebuttal_score
from decorag.schemas import AuthorityTier, DocumentStatus, EpistemicAction, EvidenceChunk

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def _paired_p_value(a: np.ndarray, b: np.ndarray, higher_is_better: bool, seed: int = 42) -> float:
    diffs = a - b
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(2000, len(diffs)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    if higher_is_better:
        return float((np.sum(perm >= obs) + 1.0) / 2001.0)
    return float((np.sum(perm <= obs) + 1.0) / 2001.0)


def _chunk(doc_id: str, text: str) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=f"{doc_id}::0",
        doc_id=doc_id,
        title=doc_id,
        text=text,
        chunk_index=0,
        authority=AuthorityTier.OFFICIAL_POLICY,
        status=DocumentStatus.ACTIVE,
        effective_date=date(2024, 1, 1),
    )


def _score_raw_coverage(
    query: str,
    passages: list[str],
    reranker: NeuralCrossEncoderReranker,
) -> float:
    """Scale-invariant raw logit sufficiency score (avoids sigmoid saturation on hard distractors)."""
    logits = reranker.score_logits(query, [p[:600] for p in passages])
    if not logits:
        return -10.0
    ordered = sorted(logits, reverse=True)
    top1 = ordered[0]
    bg = ordered[-1] if len(ordered) > 1 else top1
    margin = max(0.0, top1 - bg)
    return float(top1 + 0.15 * margin)


def _most_relevant_sentence(query: str, passage: str, reranker: NeuralCrossEncoderReranker) -> str:
    """Extract the single most query-relevant sentence from a passage for focused NLI contradiction checks."""
    sents = [s.strip() for s in _SENT_RE.split(passage.strip()) if len(s.strip()) >= 15]
    if len(sents) <= 1:
        return passage.strip()[:400]
    scores = reranker.score_logits(query, sents[:8])
    best_idx = int(np.argmax(scores))
    return sents[best_idx][:400]


def _summarize_rgb(test_insts: list[dict[str, Any]], preds: list[EpistemicAction]) -> dict[str, float]:
    accs = [1.0 if x["expected"] == p else 0.0 for x, p in zip(test_insts, preds, strict=True)]
    risks = [epistemic_risk_loss(x["expected"], p) for x, p in zip(test_insts, preds, strict=True)]
    neg_gt = [(x, p) for x, p in zip(test_insts, preds, strict=True) if x["expected"] == EpistemicAction.ABSTAIN]
    ans_gt = [(x, p) for x, p in zip(test_insts, preds, strict=True) if x["expected"] == EpistemicAction.ANSWER]
    rej_recall = sum(1.0 for _, p in neg_gt if p == EpistemicAction.ABSTAIN) / max(1, len(neg_gt))
    false_ref = sum(1.0 for _, p in ans_gt if p == EpistemicAction.ABSTAIN) / max(1, len(ans_gt))
    return {
        "action_accuracy": float(np.mean(accs)),
        "epistemic_risk": float(np.mean(risks)),
        "rejection_recall": float(rej_recall),
        "false_refusal_rate": float(false_ref),
    }


def run_e8a_rgb_benchmark(
    rgb_data: list[dict[str, Any]],
    reranker: NeuralCrossEncoderReranker,
) -> dict[str, Any]:
    """E8a: AAAI 2024 RGB Negative Rejection & Noise Robustness (cal=100 queries -> test=200 queries)."""
    rng = np.random.default_rng(42)
    order = rng.permutation(len(rgb_data))
    cal_items = [rgb_data[int(i)] for i in order[:100]]
    test_items = [rgb_data[int(i)] for i in order[100:]]

    def _build_instances(items: list[dict[str, Any]], noise_ratio: float) -> list[dict[str, Any]]:
        insts: list[dict[str, Any]] = []
        k_total = 5
        n_neg = round(k_total * noise_ratio)
        n_pos = k_total - n_neg
        for row in items:
            q = str(row["query"])
            pos = [str(p) for p in row["positive"]]
            neg = [str(p) for p in row["negative"]]
            ans_passages = pos[:max(1, n_pos)] + neg[:n_neg]
            insts.append(
                {
                    "id": f"rgb_{row['id']}_ans",
                    "coverage": _score_raw_coverage(q, ans_passages, reranker),
                    "expected": EpistemicAction.ANSWER,
                }
            )
            neg_passages = neg[:k_total]
            insts.append(
                {
                    "id": f"rgb_{row['id']}_neg",
                    "coverage": _score_raw_coverage(q, neg_passages, reranker),
                    "expected": EpistemicAction.ABSTAIN,
                }
            )
        return insts

    results_by_noise: dict[str, Any] = {}
    for noise_ratio in (0.6, 0.8):
        print(f"  [E8a RGB] Scoring noise_ratio={noise_ratio} (cal=200 insts, test=400 insts)...", flush=True)
        cal_insts = _build_instances(cal_items, noise_ratio)
        test_insts = _build_instances(test_items, noise_ratio)

        cal_pts = [
            CalibrationPoint(
                query_id=x["id"],
                coverage_score=x["coverage"],
                conflict_score=0.0,
                has_scope_split=False,
                expected_action=x["expected"],
            )
            for x in cal_insts
        ]

        noise_summary: dict[str, Any] = {}
        naive_risks = np.array([epistemic_risk_loss(x["expected"], EpistemicAction.ANSWER) for x in test_insts])
        naive_accs = np.array([1.0 if x["expected"] == EpistemicAction.ANSWER else 0.0 for x in test_insts])
        noise_summary["v0_naive_or_llamaindex"] = {
            "action_accuracy": float(np.mean(naive_accs)),
            "epistemic_risk": float(np.mean(naive_risks)),
            "rejection_recall": 0.0,
            "false_refusal_rate": 0.0,
        }

        for alpha in (0.05, 0.10, 0.15):
            # RGB is an abstention-only task a priori -> abs_budget_share=1.0 fixed before seeing D_cal
            crc = calibrate_decoupled_4state_crc(cal_pts, alpha=alpha, abs_budget_share=1.0)
            deco_preds = [
                predict_4state_action(x["coverage"], 0.0, False, crc.lambda_cov, crc.lambda_conf)
                for x in test_insts
            ]
            stats = _summarize_rgb(test_insts, deco_preds)
            stats["lambda_cov"] = crc.lambda_cov
            deco_accs = np.array([1.0 if x["expected"] == p else 0.0 for x, p in zip(test_insts, deco_preds, strict=True)])
            deco_risks = np.array([epistemic_risk_loss(x["expected"], p) for x, p in zip(test_insts, deco_preds, strict=True)])
            stats["p_acc_vs_naive"] = _paired_p_value(deco_accs, naive_accs, higher_is_better=True)
            stats["p_risk_vs_naive"] = _paired_p_value(deco_risks, naive_risks, higher_is_better=False)
            noise_summary[f"deco_4crc_alpha_{alpha:.2f}"] = stats

        results_by_noise[f"noise_{noise_ratio:.1f}"] = noise_summary

    return {
        "benchmark": "RGB-AAAI2024",
        "n_cal_queries": len(cal_items),
        "n_test_queries": len(test_items),
        "n_test_instances_per_noise": len(test_items) * 2,
        "results": results_by_noise,
    }


def run_e8b_wikicontradict_benchmark(
    wc_data: list[dict[str, Any]],
    rgb_data: list[dict[str, Any]],
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    """E8b: Real-World External 3-State Epistemic Benchmark (NeurIPS 2024 IBM WikiContradict + AAAI 2024 RGB)."""
    seen_qids: set[int] = set()
    wc_unique: list[dict[str, Any]] = []
    for row in wc_data:
        qid = int(row["question_ID"])
        if qid not in seen_qids:
            seen_qids.add(qid)
            wc_unique.append(row)

    print(
        f"  [E8b WikiContradict+RGB] Scoring {len(wc_unique)} contradictions + 200 clean pairs + 150 unanswerables...",
        flush=True,
    )

    instances: list[dict[str, Any]] = []
    sent_pairs: list[tuple[str, str]] = []
    para_pairs: list[tuple[str, str]] = []
    pair_targets: list[int] = []

    # 1. 253 WikiContradict contradictory pairs
    for row in wc_unique:
        q = str(row["question"])
        c1 = str(row["context1"])
        c2 = str(row["context2"])
        cov = _score_raw_coverage(q, [c1, c2], reranker)
        sym_score, _ = compute_rebuttal_score(_chunk("wc_1", c1), _chunk("wc_2", c2))
        s1 = _most_relevant_sentence(q, c1, reranker)
        s2 = _most_relevant_sentence(q, c2, reranker)
        idx = len(instances)
        instances.append(
            {
                "id": f"wc_{row['question_ID']}",
                "source": "wikicontradict",
                "subtype": str(row.get("contradictType", "Explicit")),
                "coverage": cov,
                "sym_conflict": sym_score,
                "nli_conflict": 0.0,
                "expected": EpistemicAction.ESCALATE_CONFLICT,
            }
        )
        sent_pairs.append((s1, s2))
        para_pairs.append((c1, c2))
        pair_targets.append(idx)

    # 2. 200 RGB clean positive pairs -> ANSWER (tests Clean False-Alarm Rate)
    clean_count = 0
    for row in rgb_data:
        pos = [str(p) for p in row["positive"]]
        if len(pos) < 2:
            continue
        q = str(row["query"])
        c1, c2 = pos[0], pos[1]
        cov = _score_raw_coverage(q, [c1, c2], reranker)
        sym_score, _ = compute_rebuttal_score(_chunk("rgb_p1", c1), _chunk("rgb_p2", c2))
        s1 = _most_relevant_sentence(q, c1, reranker)
        s2 = _most_relevant_sentence(q, c2, reranker)
        idx = len(instances)
        instances.append(
            {
                "id": f"rgb_clean_{row['id']}",
                "source": "rgb_clean",
                "subtype": "CleanMultiDoc",
                "coverage": cov,
                "sym_conflict": sym_score,
                "nli_conflict": 0.0,
                "expected": EpistemicAction.ANSWER,
            }
        )
        sent_pairs.append((s1, s2))
        para_pairs.append((c1, c2))
        pair_targets.append(idx)
        clean_count += 1
        if clean_count >= 200:
            break

    # 3. 150 RGB all-negative unanswerables -> ABSTAIN
    for row in rgb_data[:150]:
        q = str(row["query"])
        negs = [str(p) for p in row["negative"][:5]]
        cov = _score_raw_coverage(q, negs, reranker)
        idx = len(instances)
        instances.append(
            {
                "id": f"rgb_unans_{row['id']}",
                "source": "rgb_unanswerable",
                "subtype": "Unanswerable",
                "coverage": cov,
                "sym_conflict": 0.0,
                "nli_conflict": 0.0,
                "expected": EpistemicAction.ABSTAIN,
            }
        )
        if len(negs) >= 2:
            s1 = _most_relevant_sentence(q, negs[0], reranker)
            s2 = _most_relevant_sentence(q, negs[1], reranker)
            sent_pairs.append((s1, s2))
            para_pairs.append((negs[0], negs[1]))
            pair_targets.append(idx)

    # Batched Neural NLI on BOTH query-focused sentence pairs and full paragraphs
    t0 = time.perf_counter()
    sent_probs = nli.contradiction_probs(sent_pairs)
    para_probs = nli.contradiction_probs(para_pairs)
    nli_ms_per_pair = (time.perf_counter() - t0) * 1000.0 / max(1, len(sent_pairs))
    for inst_idx, sp_val, pp_val in zip(pair_targets, sent_probs, para_probs, strict=True):
        instances[inst_idx]["nli_conflict"] = float(max(sp_val, pp_val))
    print(f"  [E8b] Scored {len(sent_pairs)} focused+para pairs with neural NLI ({nli_ms_per_pair:.1f} ms/inst)", flush=True)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(instances))
    cal_insts = [instances[int(i)] for i in perm[:180]]
    test_insts = [instances[int(i)] for i in perm[180:]]

    def _to_cal_pts(arr: list[dict[str, Any]], use_nli: bool) -> list[CalibrationPoint]:
        return [
            CalibrationPoint(
                query_id=x["id"],
                coverage_score=x["coverage"],
                conflict_score=max(x["nli_conflict"], x["sym_conflict"]) if use_nli else x["sym_conflict"],
                has_scope_split=False,
                expected_action=x["expected"],
            )
            for x in arr
        ]

    def _eval_preds(arr: list[dict[str, Any]], preds: list[EpistemicAction]) -> dict[str, float]:
        accs = [1.0 if x["expected"] == p else 0.0 for x, p in zip(arr, preds, strict=True)]
        risks = [epistemic_risk_loss(x["expected"], p) for x, p in zip(arr, preds, strict=True)]
        wc_all = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "wikicontradict"]
        wc_exp = [(x, p) for x, p in wc_all if x["subtype"] == "Explicit"]
        wc_imp = [(x, p) for x, p in wc_all if x["subtype"] != "Explicit"]
        clean = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "rgb_clean"]
        unans = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "rgb_unanswerable"]

        return {
            "action_accuracy": float(np.mean(accs)),
            "epistemic_risk": float(np.mean(risks)),
            "conflict_catch_all": sum(1.0 for _, p in wc_all if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_all)),
            "conflict_catch_explicit": sum(1.0 for _, p in wc_exp if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_exp)),
            "conflict_catch_implicit": sum(1.0 for _, p in wc_imp if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_imp)),
            "clean_false_alarm_rate": sum(1.0 for _, p in clean if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(clean)),
            "clean_answer_utility": sum(1.0 for _, p in clean if p == EpistemicAction.ANSWER) / max(1, len(clean)),
            "unans_rejection_recall": sum(1.0 for _, p in unans if p == EpistemicAction.ABSTAIN) / max(1, len(unans)),
        }

    target_alpha = 0.20
    naive_preds = [EpistemicAction.ANSWER] * len(test_insts)

    lam_bin, _ = calibrate_binary_crc(_to_cal_pts(cal_insts, use_nli=False), alpha=target_alpha, full_loss=False)
    traq_preds = [
        EpistemicAction.ABSTAIN if x["coverage"] < lam_bin else EpistemicAction.ANSWER
        for x in test_insts
    ]

    lam_bin_full, _ = calibrate_binary_crc(_to_cal_pts(cal_insts, use_nli=False), alpha=target_alpha, full_loss=True)
    bin_full_preds = [
        EpistemicAction.ABSTAIN if x["coverage"] < lam_bin_full else EpistemicAction.ANSWER
        for x in test_insts
    ]

    # Fixed a priori 50/50 risk split (independent of D_cal labels -> preserves exchangeability!)
    sym_crc = calibrate_decoupled_4state_crc(_to_cal_pts(cal_insts, use_nli=False), alpha=target_alpha, abs_budget_share=0.5)
    sym_preds = [
        predict_4state_action(x["coverage"], x["sym_conflict"], False, sym_crc.lambda_cov, sym_crc.lambda_conf)
        for x in test_insts
    ]

    deco_crc = calibrate_decoupled_4state_crc(_to_cal_pts(cal_insts, use_nli=True), alpha=target_alpha, abs_budget_share=0.5)
    deco_preds = [
        predict_4state_action(
            x["coverage"],
            max(x["nli_conflict"], x["sym_conflict"]),
            False,
            deco_crc.lambda_cov,
            deco_crc.lambda_conf,
        )
        for x in test_insts
    ]

    summary = {
        "v0_naive_or_llamaindex": _eval_preds(test_insts, naive_preds),
        "binary_crc_abstention_only": _eval_preds(test_insts, traq_preds),
        "binary_crc_full_loss": _eval_preds(test_insts, bin_full_preds),
        "deco_symbolic_only_ablation": _eval_preds(test_insts, sym_preds),
        "v2_deco_rag_full": _eval_preds(test_insts, deco_preds),
    }

    deco_acc_v = np.array([1.0 if x["expected"] == p else 0.0 for x, p in zip(test_insts, deco_preds, strict=True)])
    deco_risk_v = np.array([epistemic_risk_loss(x["expected"], p) for x, p in zip(test_insts, deco_preds, strict=True)])
    sig: dict[str, dict[str, float]] = {}
    for b_name, b_preds in (
        ("v0_naive_or_llamaindex", naive_preds),
        ("binary_crc_abstention_only", traq_preds),
        ("binary_crc_full_loss", bin_full_preds),
        ("deco_symbolic_only_ablation", sym_preds),
    ):
        b_acc_v = np.array([1.0 if x["expected"] == p else 0.0 for x, p in zip(test_insts, b_preds, strict=True)])
        b_risk_v = np.array([epistemic_risk_loss(x["expected"], p) for x, p in zip(test_insts, b_preds, strict=True)])
        sig[b_name] = {
            "delta_acc": float(np.mean(deco_acc_v - b_acc_v)),
            "p_acc": _paired_p_value(deco_acc_v, b_acc_v, higher_is_better=True),
            "delta_risk": float(np.mean(deco_risk_v - b_risk_v)),
            "p_risk": _paired_p_value(deco_risk_v, b_risk_v, higher_is_better=False),
        }

    # 10-seed Pareto sweep comparing Decoupled 4-CRC vs Binary CRC (Abstention-Only & Full-Loss)
    pareto: dict[str, dict[str, float]] = {}
    for alpha in (0.10, 0.15, 0.20, 0.25, 0.30):
        d_risks, d_accs, d_utils = [], [], []
        t_risks, t_accs, t_utils = [], [], []
        bf_risks, bf_accs, bf_utils = [], [], []
        for s in range(10):
            r = np.random.default_rng(500 + s)
            p_idx = r.permutation(len(instances))
            c_arr = [instances[int(i)] for i in p_idx[:180]]
            t_arr = [instances[int(i)] for i in p_idx[180:]]

            dc = calibrate_decoupled_4state_crc(_to_cal_pts(c_arr, use_nli=True), alpha=alpha, abs_budget_share=0.5)
            dp = [
                predict_4state_action(x["coverage"], max(x["nli_conflict"], x["sym_conflict"]), False, dc.lambda_cov, dc.lambda_conf)
                for x in t_arr
            ]
            d_eval = _eval_preds(t_arr, dp)
            d_risks.append(d_eval["epistemic_risk"])
            d_accs.append(d_eval["action_accuracy"])
            d_utils.append(d_eval["clean_answer_utility"])

            lb, _ = calibrate_binary_crc(_to_cal_pts(c_arr, use_nli=False), alpha=alpha, full_loss=False)
            tp = [EpistemicAction.ABSTAIN if x["coverage"] < lb else EpistemicAction.ANSWER for x in t_arr]
            t_eval = _eval_preds(t_arr, tp)
            t_risks.append(t_eval["epistemic_risk"])
            t_accs.append(t_eval["action_accuracy"])
            t_utils.append(t_eval["clean_answer_utility"])

            lbf, _ = calibrate_binary_crc(_to_cal_pts(c_arr, use_nli=False), alpha=alpha, full_loss=True)
            bfp = [EpistemicAction.ABSTAIN if x["coverage"] < lbf else EpistemicAction.ANSWER for x in t_arr]
            bf_eval = _eval_preds(t_arr, bfp)
            bf_risks.append(bf_eval["epistemic_risk"])
            bf_accs.append(bf_eval["action_accuracy"])
            bf_utils.append(bf_eval["clean_answer_utility"])

        pareto[f"{alpha:.2f}"] = {
            "deco_risk_mean": float(np.mean(d_risks)),
            "deco_risk_std": float(np.std(d_risks)),
            "deco_acc_mean": float(np.mean(d_accs)),
            "deco_clean_util_mean": float(np.mean(d_utils)),
            "bin_abs_risk_mean": float(np.mean(t_risks)),
            "bin_abs_risk_std": float(np.std(t_risks)),
            "bin_abs_acc_mean": float(np.mean(t_accs)),
            "bin_abs_clean_util_mean": float(np.mean(t_utils)),
            "bin_full_risk_mean": float(np.mean(bf_risks)),
            "bin_full_risk_std": float(np.std(bf_risks)),
            "bin_full_acc_mean": float(np.mean(bf_accs)),
            "bin_full_clean_util_mean": float(np.mean(bf_utils)),
        }

    return {
        "benchmark": "WikiContradict-NeurIPS2024 + RGB-AAAI2024",
        "total_external_instances": len(instances),
        "n_cal": len(cal_insts),
        "n_test": len(test_insts),
        "target_alpha": target_alpha,
        "deco_crc_params": dict(deco_crc.__dict__),
        "nli_ms_per_pair": nli_ms_per_pair,
        "summary": summary,
        "significance_vs_deco": sig,
        "ten_seed_pareto": pareto,
    }


def main() -> None:
    rgb_data = json.loads(Path("data/external/rgb_en.json").read_text(encoding="utf-8"))
    wc_data = json.loads(Path("data/external/wikicontradict.json").read_text(encoding="utf-8"))

    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")

    print("=== Running E8a: Public RGB (AAAI 2024) Negative Rejection & Noise Robustness ===", flush=True)
    e8a = run_e8a_rgb_benchmark(rgb_data, reranker)
    for noise_k, table in e8a["results"].items():
        print(f"\n--- RGB ({noise_k}, blind test N=400) ---")
        for m_name, s in table.items():
            print(
                f"  {m_name:24s} | Acc={s['action_accuracy']:.3f} Risk={s['epistemic_risk']:.3f} "
                f"RejRec={s['rejection_recall']:.3f} FalseRef={s['false_refusal_rate']:.3f}"
            )

    print("\n=== Running E8b: Public WikiContradict (NeurIPS 2024) + RGB 3-State Epistemic Benchmark ===", flush=True)
    e8b = run_e8b_wikicontradict_benchmark(wc_data, rgb_data, reranker, nli)
    print(f"\n--- Blind External Test (N={e8b['n_test']}, target alpha={e8b['target_alpha']}) ---")
    for m_name, s in e8b["summary"].items():
        print(
            f"  {m_name:28s} | Acc={s['action_accuracy']:.3f} Risk={s['epistemic_risk']:.3f} "
            f"ConfCatch={s['conflict_catch_all']:.3f} (Exp={s['conflict_catch_explicit']:.3f}, Imp={s['conflict_catch_implicit']:.3f}) "
            f"CleanFAR={s['clean_false_alarm_rate']:.3f} RejRec={s['unans_rejection_recall']:.3f}"
        )
    print("\n--- Paired Bootstrap Significance vs DECO-RAG (N=423) ---")
    for b_name, st in e8b["significance_vs_deco"].items():
        print(
            f"  vs {b_name:28s} | dAcc={st['delta_acc']:+.3f} (p={st['p_acc']:.4f}) | "
            f"dRisk={st['delta_risk']:+.3f} (p={st['p_risk']:.4f})"
        )
    print("\n--- 10-Seed Pareto Sweep (DECO Decoupled 4-CRC vs Binary CRC on Real External Data) ---")
    for a_k, p_row in e8b["ten_seed_pareto"].items():
        print(
            f"  alpha={a_k} | DECO Risk={p_row['deco_risk_mean']:.3f}+/-{p_row['deco_risk_std']:.3f} Acc={p_row['deco_acc_mean']:.3f} Util={p_row['deco_clean_util_mean']:.3f} || "
            f"BinAbs Risk={p_row['bin_abs_risk_mean']:.3f} Util={p_row['bin_abs_clean_util_mean']:.3f} || "
            f"BinFull Risk={p_row['bin_full_risk_mean']:.3f} Acc={p_row['bin_full_acc_mean']:.3f} Util={p_row['bin_full_clean_util_mean']:.3f}"
        )

    out_path = Path("results/external_rgb_wikicontradict.json")
    out_path.write_text(json.dumps({"e8a_rgb": e8a, "e8b_wikicontradict": e8b}, indent=2), encoding="utf-8")
    print(f"\nSaved external benchmark results -> {out_path}")


if __name__ == "__main__":
    main()
