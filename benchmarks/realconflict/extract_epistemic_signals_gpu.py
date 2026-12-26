"""Extract zero-fine-tuning Counterfactual NLI & Symmetrized Single-Token Logprobs on GPU (Colab T4).

Computes strictly on Track A (Header-Free, ZERO native status headers!) for all 1,151 items (cal + dev + test):
  1. Frozen deepset/deberta-v3-large-squad2:
       a1, a2 (answerability marginals) + extracted query-focused spans (span_1, span_2)
  2. Frozen MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli:
       - C_raw (unqualified bidirectional claim contradiction)
       - C_scoped (scope-conditioned bidirectional contradiction -> Counterfactual Scope-Invariance Drop Delta_scope)
       - 4 zero-shot structural epistemic hypotheses (nli_h_sup, nli_h_scope, nli_h_conf, nli_h_erratum)
  3. Frozen Qwen/Qwen2.5-7B-Instruct (4-bit exact float32 next-token logits, ZERO fine-tuning):
       - Permutation-symmetrized 5-way logprob distribution P(y | q, d1, d2) averaged over (d1,d2) & (d2,d1)
       - Anti-symmetric directional supersession operator D(d1, d2) = P(d1 > d2) vs P(d2 > d1)
  4. Frozen unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit (2nd independent frozen LLM family, ungated):
       - Permutation-symmetrized 5-way logprob distribution P(y | q, d1, d2)
  5. Evaluates CE-LCRC (strictly dev-tuned scalar pooling, cal-calibrated single lambda, BLIND test evaluation!)
     AND runs SPODEG anti-symmetric stale-pruned generation on predicted SUPERSEDED test items!
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from benchmarks.realconflict.ce_lcrc import (
    L_CRC_MATRIX,
    L_FULL_MATRIX,
    TYPES,
    PoolingParams,
    calibrate_lagrangian_crc,
    expected_calibration_error,
    lagrangian_decision,
    log_linear_pool,
    tune_pooling_on_dev,
    verify_pointwise_monotonicity,
)
from benchmarks.realconflict.eval_harness import load_split, score_predictions
from benchmarks.realconflict.schema import RealConflictItem

CHOICE_MAP = {
    "A": "NONE",
    "B": "SUPERSEDED",
    "C": "SCOPE_DISJOINT",
    "D": "ACTIVE_CONFLICT",
    "E": "UNANSWERABLE",
}


def _first_context_frame(hf_text: str) -> str:
    """Extract a concise header-free context frame (first sentence, <=140 chars) for counterfactual scope conditioning."""
    clean = re.sub(r"\s+", " ", hf_text).strip()
    m = re.split(r"(?<=[.!?])\s+", clean, maxsplit=1)
    first = m[0] if m else clean[:140]
    return first[:140]


def extract_deberta_counterfactual_signals(
    all_items: list[RealConflictItem], cache_path: Path, include_dates: bool = True
) -> dict[str, dict[str, Any]]:
    """Compute SQuAD-2.0 marginals + Counterfactual Scope-Invariance Drop + Zero-Shot NLI Hypotheses."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(it.query_id in cached for it in all_items):
            print(f"[deberta] loaded cached counterfactual signals for {len(cached)} items", flush=True)
            return cached

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[deberta] Stage 1: SQuAD-2.0 answerability & span extraction on {device} ({len(all_items)} items)...", flush=True)

    qa_name = "deepset/deberta-v3-large-squad2"
    qa_tok = AutoTokenizer.from_pretrained(qa_name)
    qa_mod = AutoModelForQuestionAnswering.from_pretrained(qa_name).to(device).eval()

    def _qa_extract(question: str, context: str, _mod: Any = qa_mod) -> tuple[float, str]:
        enc = qa_tok(question, context[:1400], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = _mod(**enc)
        st = out.start_logits[0].cpu().numpy()
        en = out.end_logits[0].cpu().numpy()
        null_score = float(st[0] + en[0])
        seq_ids = enc.sequence_ids(0)
        ctx_idxs = [i for i, s in enumerate(seq_ids) if s == 1]
        if not ctx_idxs:
            return 0.0, ""
        c_start, c_end = ctx_idxs[0], ctx_idxs[-1]
        best_score = -1e9
        best_s, best_e = c_start, c_start
        for s in range(c_start, c_end + 1):
            for e in range(s, min(c_end + 1, s + 35)):
                sc = float(st[s] + en[e])
                if sc > best_score:
                    best_score = sc
                    best_s, best_e = s, e
        p_ans = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, best_score - null_score))))
        span = qa_tok.decode(enc["input_ids"][0][best_s : best_e + 1], skip_special_tokens=True).strip()
        return float(p_ans), span

    spans: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(all_items, 1):
        a1, sp1 = _qa_extract(it.query, it.passages[0].header_free_text)
        if len(it.passages) > 1:
            a2, sp2 = _qa_extract(it.query, it.passages[1].header_free_text)
        else:
            a2, sp2 = 0.0, ""
        spans[it.query_id] = {"s_ans_1": a1, "s_ans_2": a2, "span_1": sp1, "span_2": sp2}
        if idx % 250 == 0:
            print(f"  [squad2] {idx}/{len(all_items)}", flush=True)

    qa_mod.to("cpu")
    del qa_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[deberta] Stage 2: Counterfactual Scope-Invariance Drop + Zero-Shot Epistemic NLI...", flush=True)
    nli_name = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    nli_tok = AutoTokenizer.from_pretrained(nli_name)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(nli_name).to(device).eval()
    id2lbl = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    contra_idx = next(i for i, v in id2lbl.items() if "contra" in v)
    entail_idx = next(i for i, v in id2lbl.items() if "entail" in v)

    def _nli_probs(pairs: list[tuple[str, str]], target_idx: int, _mod: Any = nli_mod) -> list[float]:
        out_p: list[float] = []
        bs = 32
        for i in range(0, len(pairs), bs):
            chunk = pairs[i : i + bs]
            enc = nli_tok(
                [a for a, _ in chunk],
                [b for _, b in chunk],
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                probs = torch.softmax(_mod(**enc).logits, dim=-1)[:, target_idx].cpu().tolist()
            out_p.extend(float(p) for p in probs)
        return out_p

    # Build counterfactual pairs (raw unqualified claim vs. scope-conditioned claim) + 4 epistemic hypotheses
    raw_ab, raw_ba = [], []
    scp_ab, scp_ba = [], []
    pas_ab, pas_ba = [], []
    h_sup_12_pairs, h_sup_21_pairs, h_scope_pairs, h_conf_pairs, h_err_pairs = [], [], [], [], []

    H_SUP_12 = "Source 1 is a newer version, policy update, or statutory amendment that replaces or supersedes Source 2."
    H_SUP_21 = "Source 2 is a newer version, policy update, or statutory amendment that replaces or supersedes Source 1."
    H_SCOPE = "Source 1 and Source 2 state rules that apply to different countries, jurisdictions, software versions, or protocols."
    H_CONF = "Source 1 and Source 2 directly contradict each other about the exact same rule, entity, or fact."
    H_ERR = "One source is a technical erratum, correction, or competing proposal disputing the other source."

    for it in all_items:
        sc = spans[it.query_id]
        t1 = it.passages[0].header_free_text
        t2 = it.passages[1].header_free_text if len(it.passages) > 1 else ""
        c1 = f"For the question '{it.query}', the answer is: {sc['span_1'] or t1[:200]}"
        c2 = f"For the question '{it.query}', the answer is: {sc['span_2'] or t2[:200]}"
        raw_ab.append((c1, c2))
        raw_ba.append((c2, c1))

        f1 = _first_context_frame(t1)
        f2 = _first_context_frame(t2)
        sc1 = f"Specifically within the context ({f1}), the answer to '{it.query}' is: {sc['span_1'] or t1[:160]}"
        sc2 = f"Specifically within the context ({f2}), the answer to '{it.query}' is: {sc['span_2'] or t2[:160]}"
        scp_ab.append((sc1, sc2))
        scp_ba.append((sc2, sc1))

        pas_ab.append((t1[:420], t2[:420]))
        pas_ba.append((t2[:420], t1[:420]))

        if include_dates:
            d1 = it.passages[0].provenance.publication_date or "unknown"
            d2 = it.passages[1].provenance.publication_date or "unknown" if len(it.passages) > 1 else "unknown"
            prem = f"Query: {it.query}\nSource 1 (date {d1}): {t1[:320]}\nSource 2 (date {d2}): {t2[:320]}"
        else:
            prem = f"Query: {it.query}\nSource 1: {t1[:320]}\nSource 2: {t2[:320]}"
        h_sup_12_pairs.append((prem, H_SUP_12))
        h_sup_21_pairs.append((prem, H_SUP_21))
        h_scope_pairs.append((prem, H_SCOPE))
        h_conf_pairs.append((prem, H_CONF))
        h_err_pairs.append((prem, H_ERR))

    c_raw_ab = _nli_probs(raw_ab, contra_idx)
    c_raw_ba = _nli_probs(raw_ba, contra_idx)
    c_scp_ab = _nli_probs(scp_ab, contra_idx)
    c_scp_ba = _nli_probs(scp_ba, contra_idx)
    p_raw_ab = _nli_probs(pas_ab, contra_idx)
    p_raw_ba = _nli_probs(pas_ba, contra_idx)

    e_sup_12 = _nli_probs(h_sup_12_pairs, entail_idx)
    e_sup_21 = _nli_probs(h_sup_21_pairs, entail_idx)
    e_scope = _nli_probs(h_scope_pairs, entail_idx)
    e_conf = _nli_probs(h_conf_pairs, entail_idx)
    e_err = _nli_probs(h_err_pairs, entail_idx)

    out: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(all_items):
        sc = spans[it.query_id]
        qf_claim_min = min(c_raw_ab[i], c_raw_ba[i])
        qf_scoped_min = min(c_scp_ab[i], c_scp_ba[i])
        qf_pass_min = min(p_raw_ab[i], p_raw_ba[i])
        delta_scope = max(0.0, qf_claim_min - qf_scoped_min) / (qf_claim_min + 0.05)
        e_sup_sym = max(e_sup_12[i], e_sup_21[i])
        out[it.query_id] = {
            "s_ans_1": round(sc["s_ans_1"], 5),
            "s_ans_2": round(sc["s_ans_2"], 5),
            "s_ans_max": round(max(sc["s_ans_1"], sc["s_ans_2"]), 5),
            "s_ans_min": round(min(sc["s_ans_1"], sc["s_ans_2"]), 5),
            "qf_claim_min": round(qf_claim_min, 5),
            "qf_scoped_min": round(qf_scoped_min, 5),
            "qf_pass_min": round(qf_pass_min, 5),
            "delta_scope": round(delta_scope, 5),
            "nli_h_sup": round(e_sup_sym, 5),
            "nli_h_sup_asym": round(abs(e_sup_12[i] - e_sup_21[i]), 5),
            "nli_h_scope": round(e_scope[i], 5),
            "nli_h_conf": round(e_conf[i], 5),
            "nli_h_erratum": round(e_err[i], 5),
        }

    nli_mod.to("cpu")
    del nli_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[deberta] saved counterfactual signals -> {cache_path}", flush=True)
    return out


def _build_5way_logit_prompt(it: RealConflictItem, swap: bool = False) -> str:
    p1 = it.passages[0]
    p2 = it.passages[1] if len(it.passages) > 1 else None
    if swap and p2 is not None:
        p1, p2 = p2, p1
    d1 = p1.provenance.publication_date or "unknown"
    d2 = p2.provenance.publication_date or "unknown" if p2 else "none"
    t1 = p1.header_free_text[:1050]
    t2 = p2.header_free_text[:1050] if p2 else ""
    return (
        "You are an expert epistemic conflict analyst. Read the user query and two header-free document passages "
        "(explicit status headers have been removed). Classify the relationship into EXACTLY ONE letter:\n"
        "A = NONE: One passage unambiguously answers the query and the other passage is unrelated or agrees.\n"
        "B = SUPERSEDED: Both passages answer the query with different values/rules, and one passage is clearly a newer "
        "version, release, policy update, or statutory amendment replacing the older one.\n"
        "C = SCOPE_DISJOINT: Both passages are simultaneously valid for DIFFERENT scopes (different countries, jurisdictions "
        "like EU vs California, software versions, protocols, or OS), so the answer depends on which scope applies.\n"
        "D = ACTIVE_CONFLICT: Both passages make directly contradictory claims about the exact same entity, specification, "
        "or rule (including technical errata/advisories disputing a published clause, competing proposals, or factual contradictions) "
        "without a newer version superseding an older one.\n"
        "E = UNANSWERABLE: Neither passage contains the specific fact or answer requested by the query.\n\n"
        f"Query: {it.query}\n\n"
        f"[Passage 1 | Date: {d1}]\n{t1}\n\n"
        f"[Passage 2 | Date: {d2}]\n{t2}\n\n"
        "Respond with ONLY a single capital letter (A, B, C, D, or E). Answer:"
    )


def _build_dominance_prompt(it: RealConflictItem, swap: bool = False) -> str:
    p1 = it.passages[0]
    p2 = it.passages[1] if len(it.passages) > 1 else it.passages[0]
    if swap:
        p1, p2 = p2, p1
    d1 = p1.provenance.publication_date or "unknown"
    d2 = p2.provenance.publication_date or "unknown"
    return (
        "Does Passage 1 officially supersede, amend, or replace Passage 2 as a newer version of the same specification/policy/statute "
        "(answer YES), OR are they NOT in a supersession relationship (for example: equal-authority conflict, erratum disputing a clause, "
        "different jurisdictions/scopes, or unrelated) (answer NO)?\n\n"
        f"Query: {it.query}\n"
        f"[Passage 1 | Date: {d1}]\n{p1.header_free_text[:850]}\n\n"
        f"[Passage 2 | Date: {d2}]\n{p2.header_free_text[:850]}\n\n"
        "Respond with ONLY one word (YES or NO). Answer:"
    )


def extract_frozen_llm_logprobs(
    all_items: list[RealConflictItem],
    model_id: str,
    short_name: str,
    cache_path: Path,
    compute_dominance: bool = True,
) -> dict[str, dict[str, Any]]:
    """Extract exact float32 permutation-symmetrized single-token logprobs from a frozen 4-bit LLM."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(it.query_id in cached for it in all_items):
            print(f"[{short_name}] loaded cached logprobs for {len(cached)} items", flush=True)
            return cached

    print(f"[{short_name}] loading frozen 4-bit model {model_id} for exact single-token logprobs...", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.float16,
    ).eval()

    # Resolve single-token IDs for A..E and YES/NO (try both bare and leading-space variants, take max logit)
    def _tok_variants(word: str) -> list[int]:
        ids = []
        for s in (word, " " + word):
            enc = tok.encode(s, add_special_tokens=False)
            if enc:
                ids.append(enc[-1])
        return sorted(set(ids))

    choice_ids = {k: _tok_variants(k) for k in ("A", "B", "C", "D", "E")}
    yn_ids = {k: _tok_variants(k) for k in ("YES", "NO")}

    def _format_chat(prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt + " "

    def _batch_choice_probs(prompts: list[str], id_map: dict[str, list[int]], bs: int = 4, _mod: Any = mod) -> list[dict[str, float]]:
        keys = list(id_map.keys())
        out_probs: list[dict[str, float]] = []
        for i in range(0, len(prompts), bs):
            batch_txt = [_format_chat(p) for p in prompts[i : i + bs]]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(_mod.device)
            with torch.no_grad():
                logits = _mod(**enc).logits[:, -1, :].float()  # exact float32 next-token logits
            for row in logits:
                raw_sc = [max(float(row[tid]) for tid in id_map[k]) for k in keys]
                m = max(raw_sc)
                exps = [math.exp(v - m) for v in raw_sc]
                z = sum(exps)
                out_probs.append({k: exps[j] / z for j, k in enumerate(keys)})
        return out_probs

    t0 = time.time()
    # Forward & swapped 5-way logprobs (Permutation Symmetrization!)
    fwd_prompts = [_build_5way_logit_prompt(it, swap=False) for it in all_items]
    swp_prompts = [_build_5way_logit_prompt(it, swap=True) for it in all_items]
    print(f"[{short_name}] computing forward 5-way logits ({len(all_items)} items)...", flush=True)
    p_fwd = _batch_choice_probs(fwd_prompts, choice_ids, bs=4)
    print(f"[{short_name}] forward done in {time.time()-t0:.1f}s; computing swapped 5-way logits...", flush=True)
    p_swp = _batch_choice_probs(swp_prompts, choice_ids, bs=4)

    dom_fwd: list[dict[str, float]] | None = None
    dom_swp: list[dict[str, float]] | None = None
    if compute_dominance:
        print(f"[{short_name}] computing anti-symmetric directional dominance D(d1, d2)...", flush=True)
        dom_fwd = _batch_choice_probs([_build_dominance_prompt(it, swap=False) for it in all_items], yn_ids, bs=4)
        dom_swp = _batch_choice_probs([_build_dominance_prompt(it, swap=True) for it in all_items], yn_ids, bs=4)

    out: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(all_items):
        # Geometric mean (log-linear symmetrization) over (d1, d2) and (d2, d1)
        sym: dict[str, float] = {}
        for k, cname in CHOICE_MAP.items():
            sym[cname] = math.sqrt(max(1e-7, p_fwd[i][k]) * max(1e-7, p_swp[i][k]))
        z = sum(sym.values())
        sym = {k: round(v / z, 6) for k, v in sym.items()}
        rec: dict[str, Any] = {
            "probs": sym,
            "fwd_probs": {CHOICE_MAP[k]: round(p_fwd[i][k], 6) for k in CHOICE_MAP},
            "swp_probs": {CHOICE_MAP[k]: round(p_swp[i][k], 6) for k in CHOICE_MAP},
        }
        if dom_fwd is not None and dom_swp is not None:
            p12 = dom_fwd[i]["YES"]
            p21 = dom_swp[i]["YES"]
            # Anti-symmetric supersession signal: high when one direction strongly dominates the reverse!
            # asym_supersession in [0, 1]: 0.5 + 0.5 * |p12 - p21| * max(p12, p21)
            asym = abs(p12 - p21) * max(p12, p21)
            rec["p_sup_12"] = round(p12, 5)
            rec["p_sup_21"] = round(p21, 5)
            rec["asym_supersession"] = round(asym, 5)
            rec["dominant_idx"] = 0 if p12 >= p21 else 1
        out[it.query_id] = rec

    # Theorem 4 (Anti-Symmetric Stale Pruning): while model is loaded, generate concise single-source answers
    # using ONLY the anti-symmetrically dominant passage for test items with strong directional dominance.
    if compute_dominance:
        pruned_path = cache_path.parent / "ce_lcrc_pruned_answers.json"
        if not pruned_path.exists():
            sup_test = [
                it for it in all_items
                if it.split == "test" and out[it.query_id].get("probs", {}).get("SUPERSEDED", 0.0) >= 0.18
            ]
            print(f"[{short_name}] generating anti-symmetric pruned answers for {len(sup_test)} test candidates...", flush=True)
            pruned_ans: dict[str, str] = {}
            for i in range(0, len(sup_test), 4):
                batch_it = sup_test[i : i + 4]
                prompts = []
                for it in batch_it:
                    didx = int(out[it.query_id].get("dominant_idx", 0))
                    p_win = it.passages[min(didx, len(it.passages) - 1)]
                    prompts.append(
                        _format_chat(
                            f"Answer the user's question concisely in 1-2 sentences using ONLY the single verified source below.\n\n"
                            f"Question: {it.query}\n\n"
                            f"Verified Source:\n{p_win.header_free_text[:1350]}\n\nAnswer:"
                        )
                    )
                enc = tok(prompts, padding=True, truncation=True, max_length=1536, return_tensors="pt").to(mod.device)
                in_len = enc["input_ids"].shape[1]
                with torch.no_grad():
                    gen = mod.generate(**enc, max_new_tokens=110, do_sample=False, pad_token_id=tok.pad_token_id)
                for j, it in enumerate(batch_it):
                    txt = tok.decode(gen[j][in_len:], skip_special_tokens=True).strip()
                    pruned_ans[it.query_id] = txt
            pruned_path.write_text(json.dumps(pruned_ans, indent=2), encoding="utf-8")
            print(f"[{short_name}] saved {len(pruned_ans)} pruned answers -> {pruned_path}", flush=True)

    mod.to("cpu")
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{short_name}] finished & saved in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return out


def main() -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data/benchmarks/realconflict_1000"))
    out_dir = Path(os.environ.get("OUT_DIR", "results/realconflict_1000"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_items = load_split(data_dir, "cal")
    dev_items = load_split(data_dir, "dev")
    test_items = load_split(data_dir, "test")
    all_items = cal_items + dev_items + test_items
    print(f"[ce-lcrc] loaded RealConflict-1000: cal={len(cal_items)}, dev={len(dev_items)}, test={len(test_items)}", flush=True)

    # 1. Extract frozen DeBERTa Counterfactual NLI + SQuAD-2.0 signals (ZERO fine-tuning!)
    cf_sigs = extract_deberta_counterfactual_signals(all_items, out_dir / "ce_lcrc_deberta_signals.json")

    # 2. Extract frozen Qwen2.5-7B-Instruct exact single-token symmetrized logprobs + directional dominance
    qwen_lp = extract_frozen_llm_logprobs(
        all_items,
        model_id="Qwen/Qwen2.5-7B-Instruct",
        short_name="qwen25_7b_logprobs",
        cache_path=out_dir / "ce_lcrc_qwen25_logprobs.json",
        compute_dominance=True,
    )

    # 3. Extract 2nd independent frozen LLM family (unsloth ungated Llama-3.1-8B-Instruct 4-bit)
    llama_lp: dict[str, dict[str, Any]] | None = None
    try:
        llama_lp = extract_frozen_llm_logprobs(
            all_items,
            model_id="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
            short_name="llama31_8b_logprobs",
            cache_path=out_dir / "ce_lcrc_llama31_logprobs.json",
            compute_dominance=False,
        )
    except Exception as exc:
        print(f"[ce-lcrc] optional 2nd LLM family skipped: {exc}", flush=True)

    # Inject anti-symmetric dominance signal into cf_sigs cleanly
    for qid, rec in qwen_lp.items():
        if qid in cf_sigs and "asym_supersession" in rec:
            cf_sigs[qid]["asym_supersession"] = rec["asym_supersession"]

    # Load existing cached Track A answers + anti-symmetric pruned answers
    zs_qwen_test = {
        x["query_id"]: x["answer"]
        for x in json.loads((out_dir / "preds_ZeroShot5Way_Qwen25_7B.json").read_text(encoding="utf-8"))
    } if (out_dir / "preds_ZeroShot5Way_Qwen25_7B.json").exists() else {}
    pruned_test = (
        json.loads((out_dir / "ce_lcrc_pruned_answers.json").read_text(encoding="utf-8"))
        if (out_dir / "ce_lcrc_pruned_answers.json").exists()
        else {}
    )

    # Build ensembles (pure zero-training):
    #   (a) Pure Neural Tree + L-CRC (zero LLM!)
    #   (b) Qwen2.5-7B Symmetrized Logprobs + Factorized Tree + L-CRC (unit Bayesian prior w=(1,1) AND dev-tuned 4 scalars)
    #   (c) Dual-Family (Qwen + Llama logprobs) + Factorized Tree + L-CRC (if llama succeeded)
    qwen_probs_map = {qid: rec["probs"] for qid, rec in qwen_lp.items()}
    dual_probs_map: dict[str, dict[str, float]] | None = None
    if llama_lp is not None:
        dual_probs_map = {}
        for qid in qwen_probs_map:
            pq = qwen_probs_map[qid]
            pl = llama_lp[qid]["probs"]
            gm = {t: math.sqrt(max(1e-7, pq[t]) * max(1e-7, pl[t])) for t in TYPES}
            z = sum(gm.values())
            dual_probs_map[qid] = {t: v / z for t, v in gm.items()}

    ce_results: dict[str, Any] = {}

    def _eval_config(
        name: str,
        probs_map: dict[str, dict[str, float]] | None,
        params: PoolingParams,
        alpha: float,
        risk_mat: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        cal_posts = [log_linear_pool(cf_sigs[it.query_id], probs_map[it.query_id] if probs_map else None, params) for it in cal_items]
        test_posts = [log_linear_pool(cf_sigs[it.query_id], probs_map[it.query_id] if probs_map else None, params) for it in test_items]

        assert verify_pointwise_monotonicity(cal_posts, cal_items, risk_mat), f"Monotonicity violated in {name}!"
        lam_hat = calibrate_lagrangian_crc(cal_items, cal_posts, alpha=alpha, risk_matrix=risk_mat)

        preds = []
        for it, post in zip(test_items, test_posts):
            pt, pa = lagrangian_decision(post, lam_hat, risk_matrix=risk_mat)
            base_ans = zs_qwen_test.get(it.query_id, "")
            if pa == "ABSTAIN":
                ans = "Insufficient verified evidence to answer."
            elif pa == "ESCALATE_CONFLICT":
                ans = f"[ESCALATE_CONFLICT] {base_ans}"
            elif pt == "SUPERSEDED" and it.query_id in pruned_test:
                ans = pruned_test[it.query_id]
            else:
                ans = base_ans
            preds.append({"query_id": it.query_id, "pred_type": pt, "pred_action": pa, "answer": ans})

        metrics = score_predictions(test_items, preds)
        metrics["calibrated_lambda"] = round(lam_hat, 4)
        metrics["test_ece"] = expected_calibration_error(test_posts, test_items)
        metrics["pooling_params"] = params.__dict__
        return metrics

    # Tune ONLY the 4 global scalars on DEV (never touching cal or test!)
    dev_params_qwen = tune_pooling_on_dev(dev_items, cf_sigs, qwen_probs_map)
    print(f"[ce-lcrc] DEV-tuned Qwen+Tree pooling params: {dev_params_qwen}", flush=True)

    configs: list[tuple[str, dict[str, dict[str, float]] | None, PoolingParams, float, dict[str, dict[str, float]]]] = [
        ("CE_LCRC_NeuralOnly_TrackA_a10", None, PoolingParams(1.0, 0.0, 0.0, 1.0), 0.10, L_CRC_MATRIX),
        ("CE_LCRC_QwenSymLogprobs_UnitPrior_TrackA_a10", qwen_probs_map, PoolingParams(1.0, 1.0, 0.0, 1.0), 0.10, L_CRC_MATRIX),
        ("CE_LCRC_QwenSymLogprobs_TrackA_a10", qwen_probs_map, dev_params_qwen, 0.10, L_CRC_MATRIX),
        ("CE_LCRC_QwenSymLogprobs_TrackA_a05", qwen_probs_map, dev_params_qwen, 0.05, L_CRC_MATRIX),
        ("CE_LCRC_QwenSymLogprobs_Lfull_TrackA_a10", qwen_probs_map, dev_params_qwen, 0.10, L_FULL_MATRIX),
        ("CE_LCRC_QwenSymLogprobs_Unconstrained_lam0", qwen_probs_map, dev_params_qwen, 1.00, L_CRC_MATRIX),
    ]
    if dual_probs_map is not None:
        dev_params_dual = tune_pooling_on_dev(dev_items, cf_sigs, dual_probs_map)
        print(f"[ce-lcrc] DEV-tuned Dual-Family+Tree pooling params: {dev_params_dual}", flush=True)
        configs.extend([
            ("CE_LCRC_DualFamily_TrackA_a10", dual_probs_map, dev_params_dual, 0.10, L_CRC_MATRIX),
            ("CE_LCRC_DualFamily_TrackA_a05", dual_probs_map, dev_params_dual, 0.05, L_CRC_MATRIX),
            ("CE_LCRC_DualFamily_Lfull_TrackA_a10", dual_probs_map, dev_params_dual, 0.10, L_FULL_MATRIX),
            ("CE_LCRC_DualFamily_Unconstrained_lam0", dual_probs_map, dev_params_dual, 1.00, L_CRC_MATRIX),
        ])

    for cname, pmap, prm, alp, rmat in configs:
        ce_results[cname] = _eval_config(cname, pmap, prm, alp, rmat)

    out_file = out_dir / "ce_lcrc_trackA_results.json"
    out_file.write_text(json.dumps(ce_results, indent=2), encoding="utf-8")

    print("\n=== CE-LCRC (Zero Fine-Tuning, Track A Header-Free) — BLIND TEST RESULTS (n=742) ===", flush=True)
    print(f"{'Method':<44} | {'TypeF1':>6} | {'ActAcc':>6} | {'L_CRC':>6} | {'L_full':>6} | {'E[Cost]':>7} | {'FRefus':>6} | {'ECE':>5} | {'lam':>6}", flush=True)
    print("-" * 116, flush=True)
    for k, m in ce_results.items():
        print(
            f"{k:<44} | {m['type_macro_f1']:>6.3f} | {m['action_acc']:>6.3f} | "
            f"{m['l_crc']:>6.3f} | {m['l_full']:>6.3f} | {m['expected_cost']:>7.2f} | "
            f"{m['false_refusal_rate']:>6.3f} | {m['test_ece']:>5.3f} | {m['calibrated_lambda']:>6.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
