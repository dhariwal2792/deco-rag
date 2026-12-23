"""Priority #1 (v1.5) GPU Benchmark: Answer-Support Entailment (s_ans) + Query-Focused Verification (QF-Verify).

Tests TWO core algorithmic upgrades strictly zero-shot on public external benchmarks:
  1. AAAI 2024 RGB (Negative Rejection & Noise Robustness, noise=0.6 & 0.8, cal=100 -> test=200 queries):
     - Compares passage-level relevance reranker (`s_cov`, MiniLM & BGE-reranker-large) against
       SQuAD-2.0 extractive answerability margin (`s_ans`, deepset/deberta-v3-large-squad2) under
       identical Conformal Risk Control (alpha = 0.05, 0.10, 0.15) and AUROC.
  2. NeurIPS 2024 IBM WikiContradict + RGB Clean + RGB Unanswerable (N=603, 10-seed Pareto sweep):
     - Evaluates conflict detector AUROC (253 contradictions vs 200 clean pairs):
       (a) Baseline 82M NLI (reference)
       (b) Query-Focused DeBERTa-v3-large NLI on SQuAD-extracted answer sentences & claims (zero LLM)
       (c) Query-Focused Hybrid (DeBERTa-v3-large + query-conditioned qwen2.5:7b 3-way judge)
     - Runs full 10-seed Decoupled 4-CRC vs. Always-Answer, Abstention-Only Binary CRC,
       Coverage-Only Full-Loss Binary CRC, and Conflict-Aware Binary CRC (same s_ans + s_conf!).

All CRC thresholds are calibrated strictly on D_cal with a priori fixed budget splits (zero test leakage).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import crc_controlled_risk_loss, epistemic_risk_loss
from decorag.providers.llm import OllamaLLM
from decorag.providers.neural import (
    AnswerSpanResult,
    NeuralAnswerabilityScorer,
    NeuralCrossEncoderReranker,
    NeuralNLIRebuttalDetector,
    verify_query_focused_pair_llm,
)
from decorag.reasoning.conformal import (
    CalibrationPoint,
    calibrate_binary_crc,
    calibrate_decoupled_4state_crc,
    predict_4state_action,
)
from decorag.schemas import EpistemicAction


def _auroc(y_true: list[int], y_score: list[float]) -> float:
    """Exact rank-based AUROC without sklearn dependency."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _paired_p_value(a: np.ndarray, b: np.ndarray, higher_is_better: bool, seed: int = 42) -> float:
    diffs = a - b
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(2000, len(diffs)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    if higher_is_better:
        return float((np.sum(perm >= obs) + 1.0) / 2001.0)
    return float((np.sum(perm <= obs) + 1.0) / 2001.0)


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _summarize_rgb(test_insts: list[dict[str, Any]], preds: list[EpistemicAction]) -> dict[str, float]:
    accs = [1.0 if x["expected"] == p else 0.0 for x, p in zip(test_insts, preds, strict=True)]
    risks = [crc_controlled_risk_loss(x["expected"], p) for x, p in zip(test_insts, preds, strict=True)]
    neg_gt = [(x, p) for x, p in zip(test_insts, preds, strict=True) if x["expected"] == EpistemicAction.ABSTAIN]
    ans_gt = [(x, p) for x, p in zip(test_insts, preds, strict=True) if x["expected"] == EpistemicAction.ANSWER]
    rej_recall = sum(1.0 for _, p in neg_gt if p == EpistemicAction.ABSTAIN) / max(1, len(neg_gt))
    false_ref = sum(1.0 for _, p in ans_gt if p == EpistemicAction.ABSTAIN) / max(1, len(ans_gt))
    ans_util = 1.0 - false_ref
    return {
        "action_accuracy": float(np.mean(accs)),
        "epistemic_risk": float(np.mean(risks)),
        "rejection_recall": float(rej_recall),
        "false_refusal_rate": float(false_ref),
        "answer_utility": float(ans_util),
    }


def _eval_e8b_preds(arr: list[dict[str, Any]], preds: list[EpistemicAction]) -> dict[str, float]:
    accs = [1.0 if x["expected"] == p else 0.0 for x, p in zip(arr, preds, strict=True)]
    risks = [crc_controlled_risk_loss(x["expected"], p) for x, p in zip(arr, preds, strict=True)]
    full_risks = [epistemic_risk_loss(x["expected"], p) for x, p in zip(arr, preds, strict=True)]
    wc_all = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "wikicontradict"]
    wc_exp = [(x, p) for x, p in wc_all if x["subtype"] == "Explicit"]
    wc_imp = [(x, p) for x, p in wc_all if x["subtype"] != "Explicit"]
    clean = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "rgb_clean"]
    unans = [(x, p) for x, p in zip(arr, preds, strict=True) if x["source"] == "rgb_unanswerable"]
    return {
        "action_accuracy": float(np.mean(accs)),
        "l_crc": float(np.mean(risks)),
        "l_full": float(np.mean(full_risks)),
        "conflict_catch_all": sum(1.0 for _, p in wc_all if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_all)),
        "conflict_catch_explicit": sum(1.0 for _, p in wc_exp if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_exp)),
        "conflict_catch_implicit": sum(1.0 for _, p in wc_imp if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(wc_imp)),
        "clean_false_alarm_rate": sum(1.0 for _, p in clean if p == EpistemicAction.ESCALATE_CONFLICT) / max(1, len(clean)),
        "clean_answer_utility": sum(1.0 for _, p in clean if p == EpistemicAction.ANSWER) / max(1, len(clean)),
        "unans_rejection_recall": sum(1.0 for _, p in unans if p == EpistemicAction.ABSTAIN) / max(1, len(unans)),
    }


def _detector_metrics(y_true: list[int], scores: list[float], threshold: float = 0.5) -> dict[str, float]:
    auroc = _auroc(y_true, scores)
    tp = sum(1 for y, s in zip(y_true, scores, strict=True) if y == 1 and s >= threshold)
    fp = sum(1 for y, s in zip(y_true, scores, strict=True) if y == 0 and s >= threshold)
    fn = sum(1 for y, s in zip(y_true, scores, strict=True) if y == 1 and s < threshold)
    tn = sum(1 for y, s in zip(y_true, scores, strict=True) if y == 0 and s < threshold)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    far = fp / max(1, fp + tn)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    return {
        "auroc": float(auroc),
        "recall_at_0.5": float(rec),
        "precision_at_0.5": float(prec),
        "clean_far_at_0.5": float(far),
        "f1_at_0.5": float(f1),
    }


def run_benchmark(
    rgb_path: Path,
    wc_path: Path,
    out_dir: Path,
    *,
    qa_model: str = "deepset/deberta-v3-large-squad2",
    nli_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ollama_model: str | None = "qwen2.5:7b",
    ollama_url: str = "http://localhost:11434",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_data: list[dict[str, Any]] = json.loads(rgb_path.read_text(encoding="utf-8"))
    wc_data: list[dict[str, Any]] = json.loads(wc_path.read_text(encoding="utf-8"))

    # Deduplicate WikiContradict by question_ID (exact same 253 instances as E8b)
    seen_qids: set[int] = set()
    wc_unique: list[dict[str, Any]] = []
    for row in wc_data:
        qid = int(row["question_ID"])
        if qid not in seen_qids:
            seen_qids.add(qid)
            wc_unique.append(row)

    # =========================================================================
    # STAGE 1: SQuAD-2.0 Extractive Answerability (s_ans) for RGB + WikiContradict
    # =========================================================================
    print(f"\n[Stage 1] Loading {qa_model}...", flush=True)
    qa_scorer = NeuralAnswerabilityScorer(qa_model)

    # Collect unique (query, passage) pairs across RGB (all 300 queries) and WikiContradict (253)
    pair_to_idx: dict[tuple[str, str], int] = {}
    unique_pairs: list[tuple[str, str]] = []

    def _register(q: str, p: str) -> int:
        key = (q, p)
        if key not in pair_to_idx:
            pair_to_idx[key] = len(unique_pairs)
            unique_pairs.append(key)
        return pair_to_idx[key]

    for row in rgb_data:
        q = str(row["query"])
        for p in row["positive"][:2]:
            _register(q, str(p))
        for p in row["negative"][:5]:
            _register(q, str(p))

    for row in wc_unique:
        q = str(row["question"])
        _register(q, str(row["context1"]))
        _register(q, str(row["context2"]))

    print(f"  Scoring {len(unique_pairs)} unique (query, passage) pairs with {qa_model}...", flush=True)
    t0 = time.perf_counter()
    qa_results: list[AnswerSpanResult] = qa_scorer.score_pairs_batch(unique_pairs, batch_size=32)
    qa_elapsed = time.perf_counter() - t0
    qa_ms_per_pair = (qa_elapsed * 1000.0) / max(1, len(unique_pairs))
    print(f"  Done in {qa_elapsed:.1f}s ({qa_ms_per_pair:.1f} ms/pair).", flush=True)

    del qa_scorer
    _free_gpu()

    def _qa(q: str, p: str) -> AnswerSpanResult:
        return qa_results[pair_to_idx[(q, p)]]

    # Also score MiniLM reranker logits on RGB for exact matched-split comparison + optional blend
    print(f"\n[Stage 1b] Loading baseline reranker {reranker_model}...", flush=True)
    reranker = NeuralCrossEncoderReranker(reranker_model)
    rerank_scores: dict[tuple[str, str], float] = {}
    # Score RGB pairs in batches per query
    for row in rgb_data:
        q = str(row["query"])
        cands = [str(p) for p in row["positive"][:2]] + [str(p) for p in row["negative"][:5]]
        logits = reranker.score_logits(q, [c[:600] for c in cands])
        for c, sc in zip(cands, logits, strict=True):
            rerank_scores[(q, c)] = float(sc)
    del reranker
    _free_gpu()

    # =========================================================================
    # EXPERIMENT A: AAAI 2024 RGB (s_cov vs. s_ans vs. s_ans+s_cov blend)
    # =========================================================================
    print("\n[Experiment A] Evaluating AAAI 2024 RGB (Exact same cal=100 -> test=200 split)...", flush=True)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(rgb_data))
    cal_items = [rgb_data[int(i)] for i in order[:100]]
    test_items = [rgb_data[int(i)] for i in order[100:]]

    def _rgb_cov(q: str, passages: list[str]) -> float:
        logits = sorted([rerank_scores[(q, p)] for p in passages], reverse=True)
        top1 = logits[0]
        bg = logits[-1] if len(logits) > 1 else top1
        return float(top1 + 0.15 * max(0.0, top1 - bg))

    def _rgb_ans(q: str, passages: list[str]) -> float:
        margins = sorted([_qa(q, p).margin for p in passages], reverse=True)
        top1 = margins[0]
        bg = margins[-1] if len(margins) > 1 else top1
        return float(top1 + 0.10 * max(0.0, top1 - bg))

    def _rgb_ans_pure(q: str, passages: list[str]) -> float:
        return float(max(_qa(q, p).margin for p in passages))

    def _rgb_blend(q: str, passages: list[str]) -> float:
        # Equal-scale linear blend of answerability margin and reranker logit (zero tuning on RGB)
        return float(_rgb_ans_pure(q, passages) + 0.5 * _rgb_cov(q, passages))

    rgb_out: dict[str, Any] = {
        "benchmark": "RGB-AAAI2024",
        "qa_model": qa_model,
        "reranker_model": reranker_model,
        "qa_ms_per_pair": qa_ms_per_pair,
        "n_cal_queries": len(cal_items),
        "n_test_queries": len(test_items),
        "results": {},
    }

    for noise_ratio in (0.6, 0.8):
        k_total = 5
        n_neg = round(k_total * noise_ratio)
        n_pos = k_total - n_neg

        def _build_rgb(
            items: list[dict[str, Any]],
            *,
            _k_total: int = k_total,
            _n_pos: int = n_pos,
            _n_neg: int = n_neg,
        ) -> list[dict[str, Any]]:
            arr: list[dict[str, Any]] = []
            for row in items:
                q = str(row["query"])
                pos = [str(p) for p in row["positive"]]
                neg = [str(p) for p in row["negative"]]
                ans_p = pos[: max(1, _n_pos)] + neg[:_n_neg]
                neg_p = neg[:_k_total]
                arr.append(
                    {
                        "id": f"rgb_{row['id']}_ans",
                        "s_cov": _rgb_cov(q, ans_p),
                        "s_ans": _rgb_ans_pure(q, ans_p),
                        "s_ans_margin": _rgb_ans(q, ans_p),
                        "s_blend": _rgb_blend(q, ans_p),
                        "expected": EpistemicAction.ANSWER,
                    }
                )
                arr.append(
                    {
                        "id": f"rgb_{row['id']}_neg",
                        "s_cov": _rgb_cov(q, neg_p),
                        "s_ans": _rgb_ans_pure(q, neg_p),
                        "s_ans_margin": _rgb_ans(q, neg_p),
                        "s_blend": _rgb_blend(q, neg_p),
                        "expected": EpistemicAction.ABSTAIN,
                    }
                )
            return arr

        cal_insts = _build_rgb(cal_items)
        test_insts = _build_rgb(test_items)
        y_test = [1 if x["expected"] == EpistemicAction.ANSWER else 0 for x in test_insts]

        noise_res: dict[str, Any] = {
            "test_auroc": {
                "s_cov_minilm": _auroc(y_test, [x["s_cov"] for x in test_insts]),
                "s_ans_squad2": _auroc(y_test, [x["s_ans"] for x in test_insts]),
                "s_ans_margin": _auroc(y_test, [x["s_ans_margin"] for x in test_insts]),
                "s_blend": _auroc(y_test, [x["s_blend"] for x in test_insts]),
            }
        }
        print(
            f"  [RGB noise={noise_ratio}] Test AUROC: "
            f"s_cov={noise_res['test_auroc']['s_cov_minilm']:.4f} -> "
            f"s_ans={noise_res['test_auroc']['s_ans_squad2']:.4f} | "
            f"s_blend={noise_res['test_auroc']['s_blend']:.4f}",
            flush=True,
        )

        # Single-split (seed 42) + 10-seed evaluation across alpha = 0.05, 0.10, 0.15
        for score_key in ("s_cov", "s_ans", "s_blend"):
            method_res: dict[str, Any] = {}
            for alpha in (0.05, 0.10, 0.15):
                cal_pts = [
                    CalibrationPoint(x["id"], x[score_key], 0.0, False, x["expected"])
                    for x in cal_insts
                ]
                crc = calibrate_decoupled_4state_crc(cal_pts, alpha=alpha, abs_budget_share=1.0)
                preds = [
                    predict_4state_action(x[score_key], 0.0, False, crc.lambda_cov, crc.lambda_conf)
                    for x in test_insts
                ]
                stats = _summarize_rgb(test_insts, preds)
                stats["lambda_cov"] = crc.lambda_cov

                # 10-seed cross-split stability
                all_insts = cal_insts + test_insts
                # Keep query pairs grouped by index (2 instances per query)
                n_q = len(rgb_data)
                s_accs, s_risks, s_frefs, s_utils = [], [], [], []
                for sd in range(10):
                    r_sd = np.random.default_rng(700 + sd)
                    perm_q = r_sd.permutation(n_q)
                    q_cal = {int(i) for i in perm_q[:100]}
                    c_sd = [all_insts[2 * qi + off] for qi in range(n_q) if qi in q_cal for off in (0, 1)]
                    t_sd = [all_insts[2 * qi + off] for qi in range(n_q) if qi not in q_cal for off in (0, 1)]
                    c_pts_sd = [CalibrationPoint(x["id"], x[score_key], 0.0, False, x["expected"]) for x in c_sd]
                    crc_sd = calibrate_decoupled_4state_crc(c_pts_sd, alpha=alpha, abs_budget_share=1.0)
                    p_sd = [predict_4state_action(x[score_key], 0.0, False, crc_sd.lambda_cov, crc_sd.lambda_conf) for x in t_sd]
                    st_sd = _summarize_rgb(t_sd, p_sd)
                    s_accs.append(st_sd["action_accuracy"])
                    s_risks.append(st_sd["epistemic_risk"])
                    s_frefs.append(st_sd["false_refusal_rate"])
                    s_utils.append(st_sd["answer_utility"])

                stats["ten_seed_acc_mean"] = float(np.mean(s_accs))
                stats["ten_seed_risk_mean"] = float(np.mean(s_risks))
                stats["ten_seed_risk_std"] = float(np.std(s_risks))
                stats["ten_seed_false_ref_mean"] = float(np.mean(s_frefs))
                stats["ten_seed_false_ref_std"] = float(np.std(s_frefs))
                stats["ten_seed_util_mean"] = float(np.mean(s_utils))
                method_res[f"alpha_{alpha:.2f}"] = stats

            noise_res[score_key] = method_res

            # Print alpha=0.05 and alpha=0.10 summary
            a05 = method_res["alpha_0.05"]
            a10 = method_res["alpha_0.10"]
            print(
                f"    {score_key:8s} | a=0.05: Acc={a05['action_accuracy']:.3f} Risk={a05['epistemic_risk']:.3f} "
                f"FalseRef={a05['false_refusal_rate']:.3f} (10-seed={a05['ten_seed_false_ref_mean']:.3f}) | "
                f"a=0.10: Acc={a10['action_accuracy']:.3f} Risk={a10['epistemic_risk']:.3f} "
                f"FalseRef={a10['false_refusal_rate']:.3f} (10-seed={a10['ten_seed_false_ref_mean']:.3f})",
                flush=True,
            )

        rgb_out["results"][f"noise_{noise_ratio:.1f}"] = noise_res

    (out_dir / "v15_rgb_answerability.json").write_text(json.dumps(rgb_out, indent=2), encoding="utf-8")
    print(f"  Saved -> {out_dir / 'v15_rgb_answerability.json'}", flush=True)

    # =========================================================================
    # STAGE 2: Build 603 E8b External Instances with SQuAD-2.0 Answer Spans
    # =========================================================================
    print("\n[Stage 2] Building 603 WikiContradict + RGB external instances...", flush=True)
    e8b_insts: list[dict[str, Any]] = []

    # 1. 253 WikiContradict contradictions
    for row in wc_unique:
        q = str(row["question"])
        c1 = str(row["context1"])
        c2 = str(row["context2"])
        r1 = _qa(q, c1)
        r2 = _qa(q, c2)
        e8b_insts.append(
            {
                "id": f"wc_{row['question_ID']}",
                "source": "wikicontradict",
                "subtype": str(row.get("contradictType", "Explicit")),
                "query": q,
                "c1": c1,
                "c2": c2,
                "s_ans": float(max(r1.margin, r2.margin)),
                "span1": r1.answer_span,
                "span2": r2.answer_span,
                "sent1": r1.answer_sentence,
                "sent2": r2.answer_sentence,
                "expected": EpistemicAction.ESCALATE_CONFLICT,
            }
        )

    # 2. 200 RGB clean multi-doc pairs -> ANSWER
    clean_count = 0
    for row in rgb_data:
        pos = [str(p) for p in row["positive"]]
        if len(pos) < 2:
            continue
        q = str(row["query"])
        c1, c2 = pos[0], pos[1]
        r1 = _qa(q, c1)
        r2 = _qa(q, c2)
        e8b_insts.append(
            {
                "id": f"rgb_clean_{row['id']}",
                "source": "rgb_clean",
                "subtype": "CleanMultiDoc",
                "query": q,
                "c1": c1,
                "c2": c2,
                "s_ans": float(max(r1.margin, r2.margin)),
                "span1": r1.answer_span,
                "span2": r2.answer_span,
                "sent1": r1.answer_sentence,
                "sent2": r2.answer_sentence,
                "expected": EpistemicAction.ANSWER,
            }
        )
        clean_count += 1
        if clean_count >= 200:
            break

    # 3. 150 RGB unanswerables -> ABSTAIN
    for row in rgb_data[:150]:
        q = str(row["query"])
        negs = [str(p) for p in row["negative"][:5]]
        margins = [_qa(q, p).margin for p in negs]
        r1 = _qa(q, negs[0])
        r2 = _qa(q, negs[1]) if len(negs) > 1 else r1
        e8b_insts.append(
            {
                "id": f"rgb_unans_{row['id']}",
                "source": "rgb_unanswerable",
                "subtype": "Unanswerable",
                "query": q,
                "c1": negs[0],
                "c2": negs[1] if len(negs) > 1 else negs[0],
                "s_ans": float(max(margins)),
                "span1": r1.answer_span,
                "span2": r2.answer_span,
                "sent1": r1.answer_sentence,
                "sent2": r2.answer_sentence,
                "expected": EpistemicAction.ABSTAIN,
            }
        )

    # =========================================================================
    # STAGE 3: Query-Focused DeBERTa-v3-large NLI (Zero LLM)
    # =========================================================================
    print(f"\n[Stage 3] Running Query-Focused {nli_model} on {len(e8b_insts)} pairs...", flush=True)
    nli = NeuralNLIRebuttalDetector(nli_model, aggregation="min")

    sent_pairs = [(x["sent1"], x["sent2"]) for x in e8b_insts]
    claim_pairs = [
        (
            f"Question: {x['query']} Answer: {x['span1'] or 'unknown'}. {x['sent1'][:260]}",
            f"Question: {x['query']} Answer: {x['span2'] or 'unknown'}. {x['sent2'][:260]}",
        )
        for x in e8b_insts
    ]

    t0 = time.perf_counter()
    sent_min = nli.contradiction_probs(sent_pairs, aggregation="min")
    sent_geom = nli.contradiction_probs(sent_pairs, aggregation="geom")
    claim_min = nli.contradiction_probs(claim_pairs, aggregation="min")
    claim_geom = nli.contradiction_probs(claim_pairs, aggregation="geom")
    nli_ms_per_inst = (time.perf_counter() - t0) * 1000.0 / max(1, len(e8b_insts))
    print(f"  QF-NLI done ({nli_ms_per_inst:.1f} ms/inst for all 4 views).", flush=True)

    for i, x in enumerate(e8b_insts):
        x["qf_sent_min"] = float(sent_min[i])
        x["qf_sent_geom"] = float(sent_geom[i])
        x["qf_claim_min"] = float(claim_min[i])
        x["qf_claim_geom"] = float(claim_geom[i])
        # Zero-LLM neural QF-NLI composite: max of precision sentence-min and query-claim-min
        x["qf_neural"] = float(max(sent_min[i], claim_min[i]))

    del nli
    _free_gpu()

    # =========================================================================
    # STAGE 4: Query-Focused Ollama LLM 3-Way Verifier (qwen2.5:7b)
    # =========================================================================
    llm_ms_per_inst = 0.0
    has_llm = False
    if ollama_model:
        print(f"\n[Stage 4] Running Query-Focused 3-way LLM verifier ({ollama_model}) on {len(e8b_insts)} pairs...", flush=True)
        llm = OllamaLLM(base_url=ollama_url, model=ollama_model)
        t0 = time.perf_counter()
        for idx, x in enumerate(e8b_insts):
            ver = verify_query_focused_pair_llm(
                query=x["query"],
                passage_1=x["c1"],
                passage_2=x["c2"],
                span_1=x["span1"],
                span_2=x["span2"],
                sent_1=x["sent1"],
                sent_2=x["sent2"],
                llm=llm,
            )
            x["qf_llm_score"] = float(ver.llm_conflict_score)
            x["qf_llm_verdict"] = ver.verdict
            x["qf_hybrid"] = float(0.25 * x["qf_neural"] + 0.75 * ver.llm_conflict_score)
            if (idx + 1) % 100 == 0 or (idx + 1) == len(e8b_insts):
                elapsed = time.perf_counter() - t0
                print(f"    LLM verified {idx + 1}/{len(e8b_insts)} ({elapsed:.1f}s)", flush=True)
        llm_ms_per_inst = (time.perf_counter() - t0) * 1000.0 / max(1, len(e8b_insts))
        has_llm = True

    # =========================================================================
    # EXPERIMENT B: Conflict Detector AUROC (253 WikiContradict vs 200 RGB Clean)
    # =========================================================================
    eval_pairs = [x for x in e8b_insts if x["source"] in {"wikicontradict", "rgb_clean"}]
    y_conf = [1 if x["source"] == "wikicontradict" else 0 for x in eval_pairs]

    detectors = ["qf_sent_min", "qf_sent_geom", "qf_claim_min", "qf_claim_geom", "qf_neural"]
    if has_llm:
        detectors.extend(["qf_llm_score", "qf_hybrid"])

    auroc_summary: dict[str, Any] = {
        "n_contradictions": sum(y_conf),
        "n_clean": len(y_conf) - sum(y_conf),
        "qa_model": qa_model,
        "nli_model": nli_model,
        "ollama_model": ollama_model if has_llm else None,
        "nli_ms_per_inst": nli_ms_per_inst,
        "llm_ms_per_inst": llm_ms_per_inst,
        "detectors": {},
    }
    print("\n[Experiment B] Conflict Detector AUROC (253 WikiContradict vs 200 RGB Clean):", flush=True)
    for det_key in detectors:
        m = _detector_metrics(y_conf, [x[det_key] for x in eval_pairs], threshold=0.5)
        auroc_summary["detectors"][det_key] = m
        print(
            f"  {det_key:16s} | AUROC={m['auroc']:.4f} | Rec@0.5={m['recall_at_0.5']:.3f} | "
            f"CleanFAR@0.5={m['clean_far_at_0.5']:.3f} | Prec@0.5={m['precision_at_0.5']:.3f} | F1={m['f1_at_0.5']:.3f}",
            flush=True,
        )

    (out_dir / "v15_qf_conflict_auroc.json").write_text(json.dumps(auroc_summary, indent=2), encoding="utf-8")

    # =========================================================================
    # EXPERIMENT C: 10-Seed Decoupled 4-CRC Routing on WikiContradict + RGB (N=603)
    # =========================================================================
    print("\n[Experiment C] 10-Seed Pareto Sweep on WikiContradict + RGB (N=603, cal=180 -> test=423):", flush=True)
    conf_modes = [("qf_neural_zero_llm", "qf_neural")]
    if has_llm:
        conf_modes.append(("qf_hybrid_qwen", "qf_hybrid"))

    e8b_out: dict[str, Any] = {
        "benchmark": "WikiContradict-NeurIPS2024 + RGB-AAAI2024 (v1.5 QF-Verify + s_ans)",
        "n_total": len(e8b_insts),
        "n_cal": 180,
        "n_test": len(e8b_insts) - 180,
        "modes": {},
    }

    for mode_name, conf_key in conf_modes:
        pareto_mode: dict[str, Any] = {}
        print(f"\n  --- Mode: {mode_name} (coverage=s_ans, conflict={conf_key}) ---", flush=True)
        for alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
            # Track DECO-RAG, Conflict-Aware Binary CRC, Coverage-Only Full-Loss Binary CRC,
            # Abstention-Only Binary CRC, and Always-Answer
            buckets: dict[str, list[dict[str, float]]] = {
                "always_answer": [],
                "binary_crc_abs_only": [],
                "binary_crc_full_loss": [],
                "conflict_aware_binary_crc": [],
                "deco_4crc": [],
            }
            for sd in range(10):
                r_sd = np.random.default_rng(500 + sd)
                p_idx = r_sd.permutation(len(e8b_insts))
                c_arr = [e8b_insts[int(i)] for i in p_idx[:180]]
                t_arr = [e8b_insts[int(i)] for i in p_idx[180:]]

                c_pts = [
                    CalibrationPoint(x["id"], x["s_ans"], x[conf_key], False, x["expected"])
                    for x in c_arr
                ]

                # 1. Always-Answer
                buckets["always_answer"].append(
                    _eval_e8b_preds(t_arr, [EpistemicAction.ANSWER] * len(t_arr))
                )
                # 2. Binary CRC (Abstention-Only)
                lb_abs, _ = calibrate_binary_crc(c_pts, alpha=alpha, full_loss=False)
                buckets["binary_crc_abs_only"].append(
                    _eval_e8b_preds(
                        t_arr,
                        [EpistemicAction.ABSTAIN if x["s_ans"] < lb_abs else EpistemicAction.ANSWER for x in t_arr],
                    )
                )
                # 3. Binary CRC (Coverage-Only Full-Loss)
                lb_full, _ = calibrate_binary_crc(c_pts, alpha=alpha, full_loss=True)
                buckets["binary_crc_full_loss"].append(
                    _eval_e8b_preds(
                        t_arr,
                        [EpistemicAction.ABSTAIN if x["s_ans"] < lb_full else EpistemicAction.ANSWER for x in t_arr],
                    )
                )
                # 4. DECO-RAG Decoupled 4-CRC (fixed a priori 50/50 split)
                dc = calibrate_decoupled_4state_crc(c_pts, alpha=alpha, abs_budget_share=0.5)
                deco_preds = [
                    predict_4state_action(x["s_ans"], x[conf_key], False, dc.lambda_cov, dc.lambda_conf)
                    for x in t_arr
                ]
                buckets["deco_4crc"].append(_eval_e8b_preds(t_arr, deco_preds))

                # 5. Conflict-Aware Binary CRC (identical s_ans + s_conf thresholds, collapses ESCALATE -> ABSTAIN)
                ca_bin_preds = [
                    EpistemicAction.ABSTAIN
                    if (x["s_ans"] < dc.lambda_cov or x[conf_key] >= dc.lambda_conf)
                    else EpistemicAction.ANSWER
                    for x in t_arr
                ]
                buckets["conflict_aware_binary_crc"].append(_eval_e8b_preds(t_arr, ca_bin_preds))

            row_summary: dict[str, Any] = {}
            for b_name, b_list in buckets.items():
                row_summary[b_name] = {
                    f"{k}_mean": float(np.mean([d[k] for d in b_list]))
                    for k in b_list[0]
                }
                row_summary[b_name]["l_crc_std"] = float(np.std([d["l_crc"] for d in b_list]))
                row_summary[b_name]["action_accuracy_std"] = float(np.std([d["action_accuracy"] for d in b_list]))
                row_summary[b_name]["clean_answer_utility_std"] = float(np.std([d["clean_answer_utility"] for d in b_list]))

            pareto_mode[f"{alpha:.2f}"] = row_summary
            d = row_summary["deco_4crc"]
            bf = row_summary["binary_crc_full_loss"]
            ca = row_summary["conflict_aware_binary_crc"]
            print(
                f"    alpha={alpha:.2f} | DECO: L_CRC={d['l_crc_mean']:.3f}+/-{d['l_crc_std']:.3f} "
                f"Acc={d['action_accuracy_mean']:.3f} Util={d['clean_answer_utility_mean']:.3f} "
                f"ConfCatch={d['conflict_catch_all_mean']:.3f} CleanFAR={d['clean_false_alarm_rate_mean']:.3f} || "
                f"CA-Bin: L_CRC={ca['l_crc_mean']:.3f} Acc={ca['action_accuracy_mean']:.3f} Util={ca['clean_answer_utility_mean']:.3f} || "
                f"CovBinFull: L_CRC={bf['l_crc_mean']:.3f} Acc={bf['action_accuracy_mean']:.3f} Util={bf['clean_answer_utility_mean']:.3f}",
                flush=True,
            )

        e8b_out["modes"][mode_name] = pareto_mode

    (out_dir / "v15_wikicontradict_pareto.json").write_text(json.dumps(e8b_out, indent=2), encoding="utf-8")
    print(f"\nAll v1.5 Priority #1 results saved to {out_dir}/", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DECO-RAG v1.5 Priority #1 QF-Verify + s_ans GPU Benchmark.")
    parser.add_argument("--rgb", type=Path, default=Path("data/external/rgb_en.json"))
    parser.add_argument("--wc", type=Path, default=Path("data/external/wikicontradict.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/v15_colab"))
    parser.add_argument("--qa-model", type=str, default="deepset/deberta-v3-large-squad2")
    parser.add_argument("--nli-model", type=str, default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    parser.add_argument("--ollama-model", type=str, default="qwen2.5:7b")
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    run_benchmark(
        rgb_path=args.rgb,
        wc_path=args.wc,
        out_dir=args.out_dir,
        qa_model=args.qa_model,
        nli_model=args.nli_model,
        ollama_model=None if args.no_llm else args.ollama_model,
    )


if __name__ == "__main__":
    main()
