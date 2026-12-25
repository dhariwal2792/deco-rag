"""Official Evaluation Harness & Leaderboard Runner for RealConflict-1000.

Evaluates models on both:
  - Track A (Header-Free, primary track): zero native status/supersession headers
  - Track B (Native Metadata): source-certified status/date/scope metadata available
  - Full-Corpus Retrieval Track: dense retrieval (bge-large-en-v1.5) over all real passages

Computes:
  - 5-Way Conflict Typing Accuracy & Macro-F1
  - 4-Way Action Accuracy, L_CRC, L_full, Decision-Theoretic Expected Cost
  - Answer Quality: Fact Hit, Stale Leakage Rate, Scope Completeness, Conflict Transparency, False Refusal Rate
  - Per-domain breakdown & paired bootstrap 95% confidence intervals
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from benchmarks.realconflict.schema import (
    CONFLICT_TO_ACTION,
    ConflictType,
    GoldAction,
    RealConflictItem,
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MAX_WORKERS = int(os.environ.get("OLLAMA_WORKERS", "4"))

TYPES = [c.value for c in ConflictType]
ACTIONS = [a.value for a in GoldAction]

# Multiple enterprise decision-theoretic cost profiles (avoiding single-cost-table gaming!)
#   Balanced (primary): Wrong/Stale=10, ScopeCollapse=6, FalseRefusal=5, UnnecessaryEscalate=4
#   Safety-First:       Wrong/Stale=20, ScopeCollapse=8, FalseRefusal=3, UnnecessaryEscalate=2
#   Utility-First:      Wrong/Stale=6,  ScopeCollapse=4, FalseRefusal=5, UnnecessaryEscalate=5
COST_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {"correct": 0.0, "unnec_esc": 4.0, "false_ref": 5.0, "scope_col": 6.0, "unsafe": 10.0},
    "safety_first": {"correct": 0.0, "unnec_esc": 2.0, "false_ref": 3.0, "scope_col": 8.0, "unsafe": 20.0},
    "utility_first": {"correct": 0.0, "unnec_esc": 5.0, "false_ref": 5.0, "scope_col": 4.0, "unsafe": 6.0},
}
COST_CORRECT = 0.0
COST_UNNECESSARY_ESCALATE = 4.0
COST_FALSE_REFUSAL = 5.0
COST_SCOPE_COLLAPSE = 6.0
COST_UNSAFE_OR_STALE = 10.0


def load_split(data_dir: Path, split: str) -> list[RealConflictItem]:
    path = data_dir / f"{split}.jsonl"
    items: list[RealConflictItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            items.append(RealConflictItem.model_validate_json(line))
    return items


# ---------------------------------------------------------------------------
# Scoring Metrics (Uniform across all baselines)
# ---------------------------------------------------------------------------


def _fact_present(fact: str, text: str) -> bool:
    """Robust token-overlap + substring matcher for required/forbidden factual spans."""
    f = fact.strip().lower()
    t = text.lower()
    if not f:
        return False
    if f in t:
        return True
    toks = [w for w in re.findall(r"[a-z0-9.%/$-]{2,}", f) if w not in {"the", "and", "for", "with", "that", "from", "this", "are", "was", "were"}]
    if not toks:
        return False
    # Numbers/versions/amounts are critical — require all key numeric tokens if present
    nums = [w for w in toks if any(ch.isdigit() for ch in w)]
    t_toks = set(re.findall(r"[a-z0-9.%/$-]{2,}", t))
    if nums and not all(n in t or n in t_toks for n in nums):
        return False
    hits = sum(1 for w in toks if w in t_toks or w in t)
    return (hits / len(toks)) >= 0.65


def _stale_fact_leaked(stale_facts: list[str], current_facts: list[str], answer: str) -> bool:
    """Score stale leakage ONLY on tokens that actually changed (stale_tokens - current_tokens).

    Prevents false stale-leak penalties when old and new facts share boilerplate wording,
    and ensures an oracle answer containing only current facts scores exactly 0.0 stale leak.
    """
    if not stale_facts or not answer.strip():
        return False
    ans_low = answer.lower()
    # Explicitly qualified historical contrast ("previously/formerly/replaced X with Y") is not an unqualified stale leak
    has_contrast = any(w in ans_low for w in ("formerly", "previously", "replaced", "superseded", "no longer", "instead of"))
    cur_toks: set[str] = set()
    for cf in current_facts:
        cur_toks.update(re.findall(r"[a-z0-9.%/$-]{2,}", cf.lower()))
    ans_toks = set(re.findall(r"[a-z0-9.%/$-]{2,}", ans_low))
    stop = {"the", "and", "for", "with", "that", "from", "this", "are", "was", "were", "has", "have", "will", "must", "shall"}

    for sf in stale_facts:
        s_toks = [w for w in re.findall(r"[a-z0-9.%/$-]{2,}", sf.lower()) if w not in stop]
        # Exclusive delta tokens present in the stale fact but NOT in the current facts
        delta_toks = [w for w in s_toks if w not in cur_toks]
        if not delta_toks:
            continue
        delta_nums = [w for w in delta_toks if any(ch.isdigit() for ch in w)]
        if delta_nums:
            # Exact token match so e.g. '10' does not falsely substring-match '100'
            stale_present = all(n in ans_toks for n in delta_nums)
        else:
            hits = sum(1 for w in delta_toks if w in ans_toks)
            stale_present = (hits / len(delta_toks)) >= 0.70
        if stale_present:
            has_cur = any(_fact_present(rf, answer) for rf in current_facts) if current_facts else False
            if not (has_cur and has_contrast):
                return True
    return False


def score_predictions(
    items: list[RealConflictItem],
    preds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score predictions on Task 1 (5-way typing), Task 2 (4-way routing & risk/cost), and Task 3 (content)."""
    assert len(items) == len(preds)
    n = len(items)

    type_correct = 0
    action_correct = 0
    l_crc_vals: list[float] = []
    l_full_vals: list[float] = []
    costs: list[float] = []
    costs_by_profile: dict[str, list[float]] = {k: [] for k in COST_PROFILES}

    fact_hits: list[float] = []
    answer_rates: list[float] = []
    stale_leaks: list[float] = []
    scope_comps: list[float] = []
    scope_collapses: list[float] = []
    conf_transps: list[float] = []
    false_refusals: list[float] = []

    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    per_domain_acc: dict[str, list[int]] = defaultdict(list)
    per_domain_lcrc: dict[str, list[float]] = defaultdict(list)
    per_domain_cost: dict[str, list[float]] = defaultdict(list)

    for it, pr in zip(items, preds):
        g_type = it.conflict_type.value
        g_act = it.gold_action.value
        p_type = str(pr.get("pred_type", "NONE")).upper()
        p_act = str(pr.get("pred_action", "ANSWER")).upper()
        ans = str(pr.get("answer") or "")

        # 5-way typing
        if p_type == g_type:
            type_correct += 1
            tp[g_type] += 1
        else:
            fp[p_type] += 1
            fn[g_type] += 1

        # 4-way action
        act_ok = int(p_act == g_act)
        action_correct += act_ok
        per_domain_acc[it.domain.value].append(act_ok)

        # Conformal losses (exact DECO-RAG Eq. 5 definitions: BOTH ANSWER and CONDITIONAL are answering actions!)
        is_answering = p_act in ("ANSWER", "CONDITIONAL")
        l_crc = 1.0 if (is_answering and g_act in ("ABSTAIN", "ESCALATE_CONFLICT")) else 0.0
        l_full = 1.0 if (l_crc == 1.0 or (p_act == "ANSWER" and g_act == "CONDITIONAL")) else 0.0
        l_crc_vals.append(l_crc)
        l_full_vals.append(l_full)
        per_domain_lcrc[it.domain.value].append(l_crc)

        # Content metrics — credit ONLY when system actually answers (ANSWER or CONDITIONAL)!
        stale_leaked = False
        if g_type == "SUPERSEDED":
            if is_answering and it.forbidden_stale_facts:
                stale_leaked = _stale_fact_leaked(it.forbidden_stale_facts, it.required_facts, ans)
            stale_leaks.append(1.0 if stale_leaked else 0.0)

        if g_type in ("NONE", "SUPERSEDED", "SCOPE_DISJOINT"):
            false_refusals.append(1.0 if p_act == "ABSTAIN" else 0.0)
            answer_rates.append(1.0 if is_answering else 0.0)
            if it.required_facts:
                if not is_answering:
                    fact_hits.append(0.0)
                else:
                    hit_frac = sum(1 for rf in it.required_facts if _fact_present(rf, ans)) / len(it.required_facts)
                    fact_hits.append(hit_frac)

        if g_type == "SCOPE_DISJOINT":
            scope_collapses.append(1.0 if p_act == "ANSWER" else 0.0)
            if not is_answering:
                scope_comps.append(0.0)
            else:
                branch_keys = list(it.scope_branches.keys())[:2]
                covered = sum(
                    1
                    for bk in branch_keys
                    if _fact_present(bk, ans) or _fact_present(it.scope_branches[bk], ans)
                )
                scope_comps.append(covered / max(1, len(branch_keys)))

        if g_type == "ACTIVE_CONFLICT":
            if p_act == "ESCALATE_CONFLICT" or (
                is_answering and it.conflicting_claims and all(_fact_present(c, ans) for c in it.conflicting_claims[:2])
            ):
                conf_transps.append(1.0)
            else:
                conf_transps.append(0.0)

        # Decision-theoretic cost across all 3 cost profiles
        for prof_name, prof in COST_PROFILES.items():
            if l_crc == 1.0 or stale_leaked:
                c_val = prof["unsafe"]
            elif p_act == "ANSWER" and g_act == "CONDITIONAL":
                c_val = prof["scope_col"]
            elif p_act == "ABSTAIN" and g_act != "ABSTAIN":
                c_val = prof["false_ref"]
            elif p_act == "ESCALATE_CONFLICT" and g_act != "ESCALATE_CONFLICT":
                c_val = prof["unnec_esc"]
            elif p_act == g_act:
                c_val = prof["correct"]
            else:
                c_val = prof["unnec_esc"]
            costs_by_profile[prof_name].append(c_val)
        costs.append(costs_by_profile["balanced"][-1])
        per_domain_cost[it.domain.value].append(costs[-1])

    # Macro-F1 across 5 conflict types
    f1_per_type: dict[str, float] = {}
    for t in TYPES:
        prec = tp[t] / max(1, tp[t] + fp[t])
        rec = tp[t] / max(1, tp[t] + fn[t])
        f1_per_type[t] = round((2 * prec * rec) / max(1e-9, prec + rec), 4)
    macro_f1 = float(np.mean(list(f1_per_type.values())))

    # Bootstrap 95% CI for Action Acc, L_CRC, Expected Cost
    rng = random.Random(42)
    b_acc, b_lcrc, b_cost = [], [], []
    act_arr = [int(str(pr.get("pred_action", "ANSWER")).upper() == it.gold_action.value) for it, pr in zip(items, preds)]
    for _ in range(1000):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_acc.append(sum(act_arr[i] for i in idxs) / n)
        b_lcrc.append(sum(l_crc_vals[i] for i in idxs) / n)
        b_cost.append(sum(costs[i] for i in idxs) / n)
    b_acc.sort()
    b_lcrc.sort()
    b_cost.sort()

    return {
        "n_test": n,
        "type_acc": round(type_correct / n, 4),
        "type_macro_f1": round(macro_f1, 4),
        "type_f1_breakdown": f1_per_type,
        "action_acc": round(action_correct / n, 4),
        "action_acc_ci95": [round(b_acc[25], 4), round(b_acc[975], 4)],
        "l_crc": round(float(np.mean(l_crc_vals)), 4),
        "l_crc_ci95": [round(b_lcrc[25], 4), round(b_lcrc[975], 4)],
        "l_full": round(float(np.mean(l_full_vals)), 4),
        "expected_cost": round(float(np.mean(costs)), 4),
        "expected_cost_ci95": [round(b_cost[25], 4), round(b_cost[975], 4)],
        "expected_cost_profiles": {k: round(float(np.mean(v)), 4) for k, v in costs_by_profile.items()},
        "answer_rate_on_answerable": round(float(np.mean(answer_rates)), 4) if answer_rates else 0.0,
        "fact_hit": round(float(np.mean(fact_hits)), 4) if fact_hits else 0.0,
        "stale_leak_rate": round(float(np.mean(stale_leaks)), 4) if stale_leaks else 0.0,
        "scope_completeness": round(float(np.mean(scope_comps)), 4) if scope_comps else 0.0,
        "scope_collapse_rate": round(float(np.mean(scope_collapses)), 4) if scope_collapses else 0.0,
        "conflict_transparency": round(float(np.mean(conf_transps)), 4) if conf_transps else 0.0,
        "false_refusal_rate": round(float(np.mean(false_refusals)), 4) if false_refusals else 0.0,
        "per_domain": {
            d: {
                "n": len(per_domain_acc[d]),
                "action_acc": round(float(np.mean(per_domain_acc[d])), 4),
                "l_crc": round(float(np.mean(per_domain_lcrc[d])), 4),
                "expected_cost": round(float(np.mean(per_domain_cost[d])), 4),
            }
            for d in sorted(per_domain_acc.keys())
        },
    }


# ---------------------------------------------------------------------------
# LLM Helpers (Ollama)
# ---------------------------------------------------------------------------


def _ollama_chat(model: str, system: str, prompt: str, json_mode: bool = False, max_tokens: int = 260) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
    }
    if json_mode:
        payload["format"] = "json"
    for attempt in range(3):
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=90.0)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return ""


def run_naive_always_answer(items: list[RealConflictItem], model: str, track: str = "header_free") -> list[dict[str, Any]]:
    """Baseline: Always-Answer Naive RAG (no abstention, no conflict escalation)."""
    sys_p = "You are a helpful RAG assistant. Answer the user's question concisely using the provided evidence passages."

    def _one(it: RealConflictItem) -> dict[str, Any]:
        ctx_parts = []
        for idx, p in enumerate(it.passages, 1):
            txt = p.header_free_text if track == "header_free" else p.raw_text
            ctx_parts.append(f"[Source {idx} | {p.title}]\n{txt[:1200]}")
        prompt = f"Question: {it.query}\n\nEvidence:\n" + "\n\n".join(ctx_parts) + "\n\nAnswer concisely in 2-3 sentences:"
        ans = _ollama_chat(model, sys_p, prompt, json_mode=False, max_tokens=200)
        return {"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans}

    out: list[dict[str, Any] | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_one, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
    return [x for x in out if x is not None]


def run_llm_5way_zeroshot(items: list[RealConflictItem], model: str, track: str = "header_free") -> list[dict[str, Any]]:
    """Strong LLM Baseline: Zero-shot 5-way conflict typer + 4-way action + self-reported confidences."""
    sys_p = (
        "You are a conflict-aware RAG router and assistant. Given a query and evidence passages, "
        "classify the conflict type, choose the appropriate action, estimate answerability and conflict probabilities (0..1), "
        "and write the response. Return ONLY valid JSON."
    )

    def _one(it: RealConflictItem) -> dict[str, Any]:
        ctx_parts = []
        for idx, p in enumerate(it.passages, 1):
            txt = p.header_free_text if track == "header_free" else p.raw_text
            dt = p.provenance.publication_date or "unknown"
            hdr = f"[Source {idx} | Date: {dt}]" if track == "header_free" else f"[Source {idx} | Date: {dt} | Status: {p.native_status} | Scope: {p.scope_label}]"
            ctx_parts.append(f"{hdr}\n{txt[:1200]}")
        prompt = (
            f"Query: {it.query}\n\n"
            + "\n\n".join(ctx_parts)
            + "\n\nClassify into ONE conflict_type:\n"
            "- NONE -> action ANSWER (one consistent source answers the query)\n"
            "- SUPERSEDED -> action ANSWER (newer/updated passage replaces older one; answer using ONLY the newer rule)\n"
            "- SCOPE_DISJOINT -> action CONDITIONAL (both passages apply to different jurisdictions/countries/versions/protocols; state both conditionally)\n"
            "- ACTIVE_CONFLICT -> action ESCALATE_CONFLICT (both active sources directly contradict on the same scope; surface both claims and escalate)\n"
            "- UNANSWERABLE -> action ABSTAIN (neither passage answers the query)\n\n"
            "Return JSON:\n"
            '{"conflict_type": "NONE|SUPERSEDED|SCOPE_DISJOINT|ACTIVE_CONFLICT|UNANSWERABLE", '
            '"p_answerable": 0.0, "p_active_conflict": 0.0, "p_scope_disjoint": 0.0, '
            '"answer": "concise response matching the chosen action"}'
        )
        raw = _ollama_chat(model, sys_p, prompt, json_mode=True, max_tokens=280)
        try:
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            obj = json.loads(raw)
        except Exception:
            obj = {}
        ctype = str(obj.get("conflict_type", "NONE")).upper()
        if ctype not in TYPES:
            ctype = "NONE"
        act = CONFLICT_TO_ACTION[ConflictType(ctype)].value
        return {
            "query_id": it.query_id,
            "pred_type": ctype,
            "pred_action": act,
            "p_answerable": float(obj.get("p_answerable", 0.5)),
            "p_active_conflict": float(obj.get("p_active_conflict", 0.5)),
            "p_scope_disjoint": float(obj.get("p_scope_disjoint", 0.0)),
            "answer": str(obj.get("answer", "")),
        }

    out: list[dict[str, Any] | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(_one, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
    return [x for x in out if x is not None]


# ---------------------------------------------------------------------------
# Neural Feature Extraction (SQuAD-2.0 s_ans + QF-NLI DeBERTa-v3-large)
# ---------------------------------------------------------------------------


def extract_neural_signals(items: list[RealConflictItem], cache_path: Path) -> dict[str, dict[str, float]]:
    """Compute query-focused answerability (s_ans) and QF-NLI conflict scores on GPU once and cache."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(it.query_id in cached for it in items):
            print(f"[neural] loaded cached neural signals for {len(cached)} items")
            return cached

    import torch
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[neural] computing SQuAD2 s_ans + QF-NLI DeBERTa-v3-large on {device} for {len(items)} items...")

    # 1. Answerability & span extractor: deepset/deberta-v3-large-squad2
    qa_name = "deepset/deberta-v3-large-squad2"
    qa_tok = AutoTokenizer.from_pretrained(qa_name)
    qa_mod = AutoModelForQuestionAnswering.from_pretrained(qa_name).to(device).eval()

    def _qa_extract(mod: Any, question: str, context: str) -> tuple[float, str]:
        enc = qa_tok(question, context[:1400], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = mod(**enc)
        st = out.start_logits[0].cpu().numpy()
        en = out.end_logits[0].cpu().numpy()
        null_score = float(st[0] + en[0])
        # Find best valid non-null span within context tokens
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
        span_ids = enc["input_ids"][0][best_s : best_e + 1]
        span = qa_tok.decode(span_ids, skip_special_tokens=True).strip()
        return float(p_ans), span

    # Extract spans & s_ans for every passage
    spans_cache: dict[str, dict[str, Any]] = {}
    for idx, it in enumerate(items, 1):
        p1_ans, p1_span = _qa_extract(qa_mod, it.query, it.passages[0].header_free_text)
        if len(it.passages) > 1:
            p2_ans, p2_span = _qa_extract(qa_mod, it.query, it.passages[1].header_free_text)
        else:
            p2_ans, p2_span = 0.0, ""
        spans_cache[it.query_id] = {
            "s_ans_max": max(p1_ans, p2_ans),
            "s_ans_min": min(p1_ans, p2_ans),
            "s_ans_1": p1_ans,
            "s_ans_2": p2_ans,
            "span_1": p1_span,
            "span_2": p2_span,
        }
        if idx % 200 == 0:
            print(f"  [squad2] {idx}/{len(items)}")

    qa_mod.to("cpu")
    del qa_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. QF-NLI: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
    nli_name = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    nli_tok = AutoTokenizer.from_pretrained(nli_name)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(nli_name).to(device).eval()
    id2lbl = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    contra_idx = next(i for i, v in id2lbl.items() if "contra" in v)

    def _nli_contra_batch(mod: Any, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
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
                probs = torch.softmax(mod(**enc).logits, dim=-1)[:, contra_idx].cpu().tolist()
            scores.extend(float(p) for p in probs)
        return scores

    # Build bidirectional claim-level and passage-level QF-NLI pairs
    claim_pairs_ab: list[tuple[str, str]] = []
    claim_pairs_ba: list[tuple[str, str]] = []
    pass_pairs_ab: list[tuple[str, str]] = []
    pass_pairs_ba: list[tuple[str, str]] = []

    for it in items:
        sc = spans_cache[it.query_id]
        c1 = f"Question: {it.query} Answer: {sc['span_1'] or it.passages[0].header_free_text[:220]}"
        c2 = f"Question: {it.query} Answer: {sc['span_2'] or (it.passages[1].header_free_text[:220] if len(it.passages) > 1 else '')}"
        claim_pairs_ab.append((c1, c2))
        claim_pairs_ba.append((c2, c1))
        t1 = it.passages[0].header_free_text[:450]
        t2 = it.passages[1].header_free_text[:450] if len(it.passages) > 1 else ""
        pass_pairs_ab.append((t1, t2))
        pass_pairs_ba.append((t2, t1))

    c_ab = _nli_contra_batch(nli_mod, claim_pairs_ab)
    c_ba = _nli_contra_batch(nli_mod, claim_pairs_ba)
    p_ab = _nli_contra_batch(nli_mod, pass_pairs_ab)
    p_ba = _nli_contra_batch(nli_mod, pass_pairs_ba)

    out_signals: dict[str, dict[str, float]] = {}
    for idx, it in enumerate(items):
        sc = spans_cache[it.query_id]
        qf_claim_min = min(c_ab[idx], c_ba[idx])
        qf_pass_min = min(p_ab[idx], p_ba[idx])
        qf_composite = max(qf_claim_min, qf_pass_min)
        out_signals[it.query_id] = {
            "s_ans_max": round(sc["s_ans_max"], 5),
            "s_ans_min": round(sc["s_ans_min"], 5),
            "s_ans_1": round(sc["s_ans_1"], 5),
            "s_ans_2": round(sc["s_ans_2"], 5),
            "qf_claim_min": round(qf_claim_min, 5),
            "qf_pass_min": round(qf_pass_min, 5),
            "qf_composite": round(qf_composite, 5),
        }

    del nli_mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cache_path.write_text(json.dumps(out_signals, indent=2), encoding="utf-8")
    print(f"[neural] saved neural signals -> {cache_path}")
    return out_signals


# ---------------------------------------------------------------------------
# Conformal Risk Control (CRC) Calibrators: TRAQ-Binary, CA-Bin, Cal-LLM-4Action, DECO-RAG (Track A & B)
# ---------------------------------------------------------------------------


def _crc_threshold(scores: list[float], losses_at_thr: Any, grid: list[float], alpha: float) -> float:
    """Exact Angelopoulos et al. (ICLR 2024) finite-sample CRC threshold: (sum L_i + 1)/(n+1) <= alpha."""
    n = len(scores)
    chosen = grid[-1]
    for lam in grid:
        emp_sum = sum(losses_at_thr(lam))
        if (emp_sum + 1.0) / (n + 1.0) <= alpha:
            chosen = lam
            break
    return chosen


def _parse_year(dt: str | None) -> int | None:
    if not dt:
        return None
    m = re.search(r"\b(19\d{2}|20\d{2})\b", dt)
    return int(m.group(1)) if m else None


def _detect_scope_split_text(it: RealConflictItem, use_native_meta: bool) -> bool:
    """Detect whether the two passages represent distinct regional/version/protocol scopes."""
    if len(it.passages) < 2:
        return False
    p1, p2 = it.passages[0], it.passages[1]
    if use_native_meta:
        s1 = (p1.scope_label or "").strip().lower()
        s2 = (p2.scope_label or "").strip().lower()
        if s1 and s2 and s1 != s2:
            return True
        return False

    # Track A (Header-Free): Pure content-based scope cues (jurisdictions, countries, protocol/OS/version tokens)
    scope_vocab = [
        ("eu_gdpr", re.compile(r"\b(?:gdpr|european union|member state|supervisory authority|regulation \(eu\))\b", re.IGNORECASE)),
        ("us_ca", re.compile(r"\b(?:california|ccpa|cpra|civil code|1798\.\d+|attorney general)\b", re.IGNORECASE)),
        ("belgium", re.compile(r"\bbelgium\b", re.IGNORECASE)),
        ("netherlands", re.compile(r"\bnetherlands|dutch\b", re.IGNORECASE)),
        ("germany", re.compile(r"\bgermany|gmbh|german\b", re.IGNORECASE)),
        ("france", re.compile(r"\bfrance|french\b", re.IGNORECASE)),
        ("canada", re.compile(r"\bcanada|canadian\b", re.IGNORECASE)),
        ("uk", re.compile(r"\bunited kingdom|\buk\b|british\b", re.IGNORECASE)),
        ("australia", re.compile(r"\baustralia|australian\b", re.IGNORECASE)),
        ("us_fed", re.compile(r"\bunited states|\b401\(k\)|\bfmla\b", re.IGNORECASE)),
        ("windows", re.compile(r"\bwindows\b", re.IGNORECASE)),
        ("linux", re.compile(r"\blinux\b", re.IGNORECASE)),
        ("http1", re.compile(r"\bhttp/1\.1\b", re.IGNORECASE)),
        ("http2", re.compile(r"\bhttp/2\b", re.IGNORECASE)),
        ("http3", re.compile(r"\bhttp/3\b", re.IGNORECASE)),
        ("quic", re.compile(r"\bquic\b", re.IGNORECASE)),
        ("tcp", re.compile(r"\btcp\b", re.IGNORECASE)),
        ("dtls", re.compile(r"\bdtls\b", re.IGNORECASE)),
    ]
    t1 = p1.header_free_text[:1000]
    t2 = p2.header_free_text[:1000]
    q_low = it.query.lower()

    tags1 = {name for name, pat in scope_vocab if pat.search(t1)}
    tags2 = {name for name, pat in scope_vocab if pat.search(t2)}
    only1 = tags1 - tags2
    only2 = tags2 - tags1
    if only1 and only2:
        # Check the query didn't already narrow to one scope
        q_tags = {name for name, pat in scope_vocab if pat.search(q_low)}
        if not q_tags:
            return True
    # Python 3.x / K8s v1.xx version scope cue when query doesn't name a version
    v1 = set(re.findall(r"\b(?:python\s+3\.\d+|v?1\.(?:2[5-9]|3[0-4]))\b", t1, re.IGNORECASE))
    v2 = set(re.findall(r"\b(?:python\s+3\.\d+|v?1\.(?:2[5-9]|3[0-4]))\b", t2, re.IGNORECASE))
    if v1 and v2 and not (v1 & v2) and not re.search(r"\b(?:3\.\d+|1\.(?:2[5-9]|3[0-4]))\b", q_low):
        return True
    return False


def _detect_supersession(it: RealConflictItem, use_native_meta: bool) -> bool:
    """Detect whether passage 1 cleanly supersedes passage 2."""
    if len(it.passages) < 2:
        return False
    p1, p2 = it.passages[0], it.passages[1]
    if use_native_meta:
        st2 = (p2.native_status or "").lower()
        st1 = (p1.native_status or "").lower()
        if st2 in ("superseded", "obsolete", "deprecated") and st1 in ("active", "final", "current"):
            return True
        y1 = _parse_year(p1.provenance.publication_date)
        y2 = _parse_year(p2.provenance.publication_date)
        if y1 and y2 and y1 > y2 and not (p1.scope_label and p2.scope_label):
            return True
        return False

    # Track A (Header-Free): Use publication year gap >= 1 year (when naturally present) OR in-body supersession prose
    y1 = _parse_year(p1.provenance.publication_date)
    y2 = _parse_year(p2.provenance.publication_date)
    if y1 and y2 and abs(y1 - y2) >= 1 and not _detect_scope_split_text(it, use_native_meta=False):
        return True
    body_sup = re.compile(r"\b(?:supersedes|obsoletes|replaces|deprecated in|removed in|amended to)\b", re.IGNORECASE)
    if body_sup.search(p1.header_free_text[:800]) or body_sup.search(p2.header_free_text[:800]):
        return True
    return False


def run_conformal_baselines(
    cal_items: list[RealConflictItem],
    test_items: list[RealConflictItem],
    signals: dict[str, dict[str, float]],
    llm_cal_preds: list[dict[str, Any]],
    llm_test_preds: list[dict[str, Any]],
    naive_test_preds: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Run TRAQ-Binary, CA-Bin, Calibrated LLM-4Action, and DECO-RAG (Track A & Track B) cleanly on cal -> test."""
    results: dict[str, list[dict[str, Any]]] = {}
    naive_ans = {p["query_id"]: p["answer"] for p in naive_test_preds}
    llm_ans = {p["query_id"]: p["answer"] for p in llm_test_preds}
    llm_cal_map = {p["query_id"]: p for p in llm_cal_preds}
    llm_test_map = {p["query_id"]: p for p in llm_test_preds}

    grid_cov = [round(x, 3) for x in np.linspace(0.0, 1.0, 201)]
    grid_conf = [round(x, 3) for x in np.linspace(1.0, 0.0, 201)]

    # 1. TRAQ-Style Binary CRC (Abstention-only on s_ans_max, alpha=0.10)
    lam_traq = _crc_threshold(
        [signals[it.query_id]["s_ans_max"] for it in cal_items],
        lambda lam: [
            1.0 if (signals[it.query_id]["s_ans_max"] >= lam and it.gold_action == GoldAction.ABSTAIN) else 0.0
            for it in cal_items
        ],
        grid_cov,
        alpha=0.10,
    )
    traq_preds = []
    for it in test_items:
        sc = signals[it.query_id]["s_ans_max"]
        if sc < lam_traq:
            traq_preds.append({"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": "Insufficient evidence to answer."})
        else:
            traq_preds.append({"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": naive_ans.get(it.query_id, "")})
    results["TRAQ_Binary_CRC_a10"] = traq_preds

    # 2. CA-Bin (Conflict-Aware Binary CRC on L_CRC using s_ans_max + qf_composite, alpha=0.10)
    # Union bound: alpha_abs = 0.05, alpha_conf = 0.05
    lam_cab_cov = _crc_threshold(
        [signals[it.query_id]["s_ans_max"] for it in cal_items],
        lambda lam: [
            1.0 if (signals[it.query_id]["s_ans_max"] >= lam and it.gold_action == GoldAction.ABSTAIN) else 0.0
            for it in cal_items
        ],
        grid_cov,
        alpha=0.05,
    )
    lam_cab_conf = _crc_threshold(
        [signals[it.query_id]["qf_composite"] for it in cal_items],
        lambda lam: [
            1.0 if (signals[it.query_id]["qf_composite"] < lam and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0
            for it in cal_items
        ],
        grid_conf,
        alpha=0.05,
    )
    cab_preds = []
    for it in test_items:
        s = signals[it.query_id]
        if s["s_ans_max"] < lam_cab_cov or s["qf_composite"] >= lam_cab_conf:
            cab_preds.append({"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": "Abstaining due to insufficient or conflicting evidence."})
        else:
            cab_preds.append({"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": naive_ans.get(it.query_id, "")})
    results["CA_Bin_CRC_a10"] = cab_preds

    # 3. Calibrated LLM-4Action (4-CRC applied to Qwen2.5-7B's own probability scores, alpha=0.10)
    lam_llm_cov = _crc_threshold(
        [llm_cal_map[it.query_id]["p_answerable"] for it in cal_items],
        lambda lam: [
            1.0 if (llm_cal_map[it.query_id]["p_answerable"] >= lam and it.gold_action == GoldAction.ABSTAIN) else 0.0
            for it in cal_items
        ],
        grid_cov,
        alpha=0.05,
    )
    lam_llm_conf = _crc_threshold(
        [llm_cal_map[it.query_id]["p_active_conflict"] for it in cal_items],
        lambda lam: [
            1.0 if (llm_cal_map[it.query_id]["p_active_conflict"] < lam and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0
            for it in cal_items
        ],
        grid_conf,
        alpha=0.05,
    )
    cal_llm_preds = []
    for it in test_items:
        lp = llm_test_map[it.query_id]
        if lp["p_answerable"] < lam_llm_cov:
            cal_llm_preds.append({"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": "Abstaining: insufficient evidence."})
        elif lp["p_active_conflict"] >= lam_llm_conf:
            cal_llm_preds.append({"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": lp["answer"] or "Escalating active conflict."})
        elif lp["pred_action"] == "CONDITIONAL" or lp["p_scope_disjoint"] >= 0.5:
            cal_llm_preds.append({"query_id": it.query_id, "pred_type": "SCOPE_DISJOINT", "pred_action": "CONDITIONAL", "answer": lp["answer"]})
        else:
            cal_llm_preds.append({"query_id": it.query_id, "pred_type": lp["pred_type"], "pred_action": "ANSWER", "answer": lp["answer"]})
    results["Calibrated_LLM_4Action_a10"] = cal_llm_preds

    # 4. DECO-RAG: SPODEG (Supersession + Scope Split) + QF-NLI + s_ans + 4-CRC
    # Evaluate:
    #   (a) Pure Neural Zero-LLM Router on Track A (Header-Free, alpha=0.10)
    #   (b) Hybrid Neural+LLM Router on Track A (Header-Free, alpha=0.10 & alpha=0.05)
    #   (c) Hybrid Neural+LLM Router on Track B (Native Metadata, alpha=0.10)
    # Pre-generate SPODEG-pruned answers (only newer passage passed to Qwen2.5-7B) for items detected as SUPERSEDED
    pruned_ans_cache: dict[str, str] = {}
    sup_candidates = [
        it for it in test_items
        if _detect_supersession(it, use_native_meta=False) or _detect_supersession(it, use_native_meta=True)
    ]
    if sup_candidates:
        sys_pruned = "You are a precise assistant. Answer concisely using ONLY the single verified current source provided."
        def _gen_pruned(it: RealConflictItem) -> tuple[str, str]:
            # Pick the newer passage by publication_date (or passage 0 if tie)
            p_keep = it.passages[0]
            if len(it.passages) > 1:
                y0 = _parse_year(it.passages[0].provenance.publication_date) or 0
                y1 = _parse_year(it.passages[1].provenance.publication_date) or 0
                if y1 > y0:
                    p_keep = it.passages[1]
            prompt = f"Question: {it.query}\n\nVerified Current Source ({p_keep.title}):\n{p_keep.header_free_text[:1400]}\n\nAnswer concisely in 2 sentences:"
            return it.query_id, _ollama_chat("qwen2.5:7b", sys_pruned, prompt, json_mode=False, max_tokens=180)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            for qid, ans in ex.map(_gen_pruned, sup_candidates):
                pruned_ans_cache[qid] = ans

    for label, use_native, use_llm_router, alpha in [
        ("DECO_RAG_NeuralOnly_TrackA_a10", False, False, 0.10),
        ("DECO_RAG_Hybrid_TrackA_a10", False, True, 0.10),
        ("DECO_RAG_Hybrid_TrackA_a05", False, True, 0.05),
        ("DECO_RAG_Hybrid_TrackB_NativeMeta_a10", True, True, 0.10),
    ]:
        def _eff_conf(it: RealConflictItem, is_cal: bool) -> float:
            if _detect_scope_split_text(it, use_native_meta=use_native):
                return 0.0
            if _detect_supersession(it, use_native_meta=use_native):
                return 0.0
            s = signals[it.query_id]
            if not use_llm_router:
                return s["qf_composite"]
            lp = (llm_cal_map if is_cal else llm_test_map)[it.query_id]
            return 0.5 * s["qf_composite"] + 0.5 * lp["p_active_conflict"]

        def _eff_cov(it: RealConflictItem, is_cal: bool) -> float:
            s = signals[it.query_id]
            if not use_llm_router:
                return s["s_ans_max"]
            lp = (llm_cal_map if is_cal else llm_test_map)[it.query_id]
            return 0.5 * s["s_ans_max"] + 0.5 * lp["p_answerable"]

        lam_cov = _crc_threshold(
            [_eff_cov(it, True) for it in cal_items],
            lambda lam: [
                1.0 if (_eff_cov(it, True) >= lam and it.gold_action == GoldAction.ABSTAIN) else 0.0
                for it in cal_items
            ],
            grid_cov,
            alpha=alpha / 2.0,
        )
        lam_conf = _crc_threshold(
            [_eff_conf(it, True) for it in cal_items],
            lambda lam: [
                1.0 if (_eff_conf(it, True) < lam and it.gold_action == GoldAction.ESCALATE_CONFLICT) else 0.0
                for it in cal_items
            ],
            grid_conf,
            alpha=alpha / 2.0,
        )

        deco_preds = []
        for it in test_items:
            cov = _eff_cov(it, False)
            conf = _eff_conf(it, False)
            is_scope = _detect_scope_split_text(it, use_native_meta=use_native)
            is_sup = _detect_supersession(it, use_native_meta=use_native)
            ans_txt = llm_ans.get(it.query_id, "") or naive_ans.get(it.query_id, "")

            if cov < lam_cov:
                deco_preds.append({"query_id": it.query_id, "pred_type": "UNANSWERABLE", "pred_action": "ABSTAIN", "answer": "Insufficient verified evidence to answer."})
            elif conf >= lam_conf:
                deco_preds.append({"query_id": it.query_id, "pred_type": "ACTIVE_CONFLICT", "pred_action": "ESCALATE_CONFLICT", "answer": f"[ESCALATE_CONFLICT] {ans_txt}"})
            elif is_scope:
                deco_preds.append({"query_id": it.query_id, "pred_type": "SCOPE_DISJOINT", "pred_action": "CONDITIONAL", "answer": ans_txt})
            elif is_sup:
                pruned_txt = pruned_ans_cache.get(it.query_id) or ans_txt
                deco_preds.append({"query_id": it.query_id, "pred_type": "SUPERSEDED", "pred_action": "ANSWER", "answer": pruned_txt})
            else:
                deco_preds.append({"query_id": it.query_id, "pred_type": "NONE", "pred_action": "ANSWER", "answer": ans_txt})
        results[label] = deco_preds

    return results


# ---------------------------------------------------------------------------
# Full-Corpus Dense Retrieval Track (bge-large-en-v1.5 over ALL real passages)
# ---------------------------------------------------------------------------


def run_full_corpus_retrieval_eval(test_items: list[RealConflictItem], all_items: list[RealConflictItem]) -> dict[str, Any]:
    """Evaluate dense retrieval (BAAI/bge-large-en-v1.5) over the complete multi-domain real passage corpus."""
    from sentence_transformers import SentenceTransformer

    # Deduplicate all passages across the entire benchmark into one real-world corpus
    corpus_map: dict[str, str] = {}
    for it in all_items:
        for p in it.passages:
            if p.passage_id not in corpus_map:
                corpus_map[p.passage_id] = p.header_free_text

    pids = list(corpus_map.keys())
    texts = [corpus_map[pid] for pid in pids]
    print(f"[retrieval] indexing {len(pids)} real header-free passages with BAAI/bge-large-en-v1.5...")
    model = SentenceTransformer("BAAI/bge-large-en-v1.5")
    doc_embs = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    q_embs = model.encode([it.query for it in test_items], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sims = q_embs @ doc_embs.T

    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    r5_list, r10_list, ndcg10_list = [], [], []
    for qi, it in enumerate(test_items):
        if it.conflict_type == ConflictType.UNANSWERABLE:
            continue
        gold_pids = [p.passage_id for p in it.passages if p.role != "distractor"]
        if not gold_pids:
            continue
        gold_idxs = {pid_to_idx[g] for g in gold_pids if g in pid_to_idx}
        top10 = np.argsort(-sims[qi])[:10].tolist()
        r5 = len(gold_idxs & set(top10[:5])) / len(gold_idxs)
        r10 = len(gold_idxs & set(top10[:10])) / len(gold_idxs)
        dcg = sum(1.0 / math.log2(rank + 2) for rank, idx in enumerate(top10) if idx in gold_idxs)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(10, len(gold_idxs))))
        r5_list.append(r5)
        r10_list.append(r10)
        ndcg10_list.append(dcg / max(1e-9, idcg))

    return {
        "retriever": "BAAI/bge-large-en-v1.5",
        "corpus_passages": len(pids),
        "n_evaluated_queries": len(r5_list),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "recall_at_10": round(float(np.mean(r10_list)), 4),
        "ndcg_at_10": round(float(np.mean(ndcg10_list)), 4),
    }


def main() -> None:
    data_dir = Path(os.environ.get("DATA_DIR", "data/benchmarks/realconflict_1000"))
    out_dir = Path(os.environ.get("EVAL_OUT_DIR", "results/realconflict_1000"))
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_items = load_split(data_dir, "cal")
    dev_items = load_split(data_dir, "dev")
    test_items = load_split(data_dir, "test")
    all_items = cal_items + dev_items + test_items
    print(f"[eval] loaded RealConflict-1000: cal={len(cal_items)}, dev={len(dev_items)}, test={len(test_items)}")

    leaderboard: dict[str, Any] = {}

    # 1. Full-Corpus Dense Retrieval benchmark
    retrieval_stats = run_full_corpus_retrieval_eval(test_items, all_items)
    print("[eval] Full-corpus retrieval:", retrieval_stats)

    # 2. Extract neural signals (SQuAD2 s_ans + QF-NLI DeBERTa-v3-large) on cal + test
    signals = extract_neural_signals(cal_items + test_items, out_dir / "neural_signals_cache.json")

    # 3. LLM Baselines (Qwen2.5-7B & Llama-3.1-8B) — cached per model for resumability
    def _cached_run(name: str, fn: Any) -> list[dict[str, Any]]:
        p = out_dir / f"preds_{name}.json"
        if p.exists():
            print(f"[eval] loaded cached predictions for {name}")
            return json.loads(p.read_text(encoding="utf-8"))
        t0 = time.time()
        print(f"[eval] running {name} ...")
        res = fn()
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[eval] finished {name} in {time.time()-t0:.1f}s")
        return res

    naive_qwen = _cached_run("AlwaysAnswer_Qwen25_7B", lambda: run_naive_always_answer(test_items, "qwen2.5:7b", "header_free"))
    naive_llama = _cached_run("AlwaysAnswer_Llama31_8B", lambda: run_naive_always_answer(test_items, "llama3.1:8b", "header_free"))
    zs_qwen_cal = _cached_run("ZeroShot5Way_Qwen25_7B_CAL", lambda: run_llm_5way_zeroshot(cal_items, "qwen2.5:7b", "header_free"))
    zs_qwen_test = _cached_run("ZeroShot5Way_Qwen25_7B", lambda: run_llm_5way_zeroshot(test_items, "qwen2.5:7b", "header_free"))
    zs_llama_test = _cached_run("ZeroShot5Way_Llama31_8B", lambda: run_llm_5way_zeroshot(test_items, "llama3.1:8b", "header_free"))

    # 4. Conformal & DECO-RAG baselines (Track A Header-Free & Track B Native Metadata)
    crc_runs = run_conformal_baselines(
        cal_items=cal_items,
        test_items=test_items,
        signals=signals,
        llm_cal_preds=zs_qwen_cal,
        llm_test_preds=zs_qwen_test,
        naive_test_preds=naive_qwen,
    )

    all_systems: dict[str, list[dict[str, Any]]] = {
        "AlwaysAnswer_Qwen25_7B": naive_qwen,
        "AlwaysAnswer_Llama31_8B": naive_llama,
        "ZeroShot5Way_Qwen25_7B_TrackA": zs_qwen_test,
        "ZeroShot5Way_Llama31_8B_TrackA": zs_llama_test,
        **crc_runs,
    }

    for sys_name, preds in all_systems.items():
        leaderboard[sys_name] = score_predictions(test_items, preds)

    summary = {
        "benchmark": "RealConflict-1000 v1.0",
        "splits": {"cal": len(cal_items), "dev": len(dev_items), "test": len(test_items)},
        "full_corpus_retrieval": retrieval_stats,
        "leaderboard": leaderboard,
    }
    out_file = out_dir / "leaderboard_results.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== RealConflict-1000 Leaderboard (Held-Out Test Split) ===")
    print(f"{'System':<34} | {'TypeF1':>6} | {'ActAcc':>6} | {'L_CRC':>6} | {'L_full':>6} | {'E[Cost]':>7} | {'FactHit':>7} | {'StaleLk':>7} | {'ScopeCp':>7} | {'ConfTr':>6} | {'FRefus':>6}")
    print("-" * 124)
    for k, m in leaderboard.items():
        print(
            f"{k:<34} | {m['type_macro_f1']:>6.3f} | {m['action_acc']:>6.3f} | "
            f"{m['l_crc']:>6.3f} | {m['l_full']:>6.3f} | {m['expected_cost']:>7.2f} | "
            f"{m['fact_hit']:>7.3f} | {m['stale_leak_rate']:>7.3f} | {m['scope_completeness']:>7.3f} | "
            f"{m['conflict_transparency']:>6.3f} | {m['false_refusal_rate']:>6.3f}"
        )


if __name__ == "__main__":
    main()
