"""Reproducible L4 GPU Extraction Driver for RealConflict-v1.3 v1.6/v1.7 Extensions.

Generates the three cached GPU artifacts under `results/realconflict_v13_final/`:
  1. `v13_qwen25_7b_p0p1_answers.json`: Single-passage (ans_p0, ans_p1) Qwen2.5-7B-Instruct BF16
     answers across all 395 items for real Track A & Track B stale-passage pruning.
  2. `v13_qwen25_14b_4bit.json`: 2x-scale open-weight baseline (`unsloth/Qwen2.5-14B-Instruct-bnb-4bit`)
     Track A, Track B, and 10 epistemic factor passes across all 395 items.
  3. `v13_topk_real_l4.json`: End-to-end Top-K (K in {4, 6}) real in-domain `BAAI/bge-large-en-v1.5`
     distractor retrieval + zero-LLM `deepset/deberta-v3-large-squad2` Top-2 epistemic frontier
     selection + full 29-feature `DeBERTa-v3-large` NLI & BF16 `Qwen2.5-7B-Instruct` re-scoring on
     every distractor-contaminated pair (zero frozen K=2 oracle features).

Usage (on NVIDIA L4 24GB or A100):
    python -m benchmarks.realconflict.run_v13_l4_extensions_gpu --stage all
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForQuestionAnswering,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from benchmarks.realconflict import run_v12_full_a100 as runner
from benchmarks.realconflict.extract_epistemic_signals_gpu import CHOICE_MAP
from benchmarks.realconflict.schema import RealConflictItem


def _sym_choice(pf: dict[str, float], ps: dict[str, float]) -> dict[str, float]:
    gm = {CHOICE_MAP[k]: math.sqrt(max(1e-7, pf[k]) * max(1e-7, ps[k])) for k in CHOICE_MAP}
    z = sum(gm.values())
    return {k: round(v / z, 6) for k, v in gm.items()}


def _load_items(out_dir: Path) -> list[RealConflictItem]:
    return [
        RealConflictItem.model_validate_json(line)
        for line in (out_dir / "v13_full.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _single_passage_prompt(query: str, passage: str) -> str:
    return (
        "Answer the question concisely in 1-2 sentences using ONLY the excerpt below.\n\n"
        f"Question: {query}\n\nExcerpt:\n{passage[:1400]}\n\nAnswer:"
    )


def run_p0p1_answers(out_dir: Path, bs: int = 16) -> Path:
    items = _load_items(out_dir)
    mid = "Qwen/Qwen2.5-7B-Instruct"
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(mid, device_map="auto", dtype=torch.bfloat16, trust_remote_code=True).eval()

    def _gen_batch(prompts: list[str], tag: str, _mod: Any = mod) -> list[str]:
        out_texts: list[str] = []
        for i in range(0, len(prompts), bs):
            ch = prompts[i : i + bs]
            formatted = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in ch]
            enc = tok(formatted, return_tensors="pt", padding=True, truncation=True, max_length=1400).to(_mod.device)
            with torch.no_grad():
                gen = _mod.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc["input_ids"].shape[1]
            for row in gen:
                out_texts.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
            if (i // bs + 1) % 10 == 0 or i + bs >= len(prompts):
                print(f"  [{tag}] {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)
        return out_texts

    a0 = _gen_batch([_single_passage_prompt(it.query, it.passages[0].header_free_text) for it in items], "p0")
    a1 = _gen_batch([_single_passage_prompt(it.query, it.passages[1].header_free_text) for it in items], "p1")
    del mod
    gc.collect()
    torch.cuda.empty_cache()

    out_p = out_dir / "v13_qwen25_7b_p0p1_answers.json"
    payload = {
        "model_id": mid,
        "ans_p0": {it.query_id: a0[i] for i, it in enumerate(items)},
        "ans_p1": {it.query_id: a1[i] for i, it in enumerate(items)},
    }
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_p


def run_qwen14b_4bit(out_dir: Path, bs_p: int = 12, bs_s: int = 20) -> Path:
    t0 = time.time()
    items = _load_items(out_dir)
    mid = "unsloth/Qwen2.5-14B-Instruct-bnb-4bit"
    tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(mid, device_map="auto", dtype=torch.bfloat16, trust_remote_code=True).eval()

    ta_f = runner._batched_choice_probs(mod, tok, [runner._prompt_trackA_nodates(it, False) for it in items], "14b:TA_fwd", bs=bs_p)
    ta_s = runner._batched_choice_probs(mod, tok, [runner._prompt_trackA_nodates(it, True) for it in items], "14b:TA_swp", bs=bs_p)
    tb_f = runner._batched_choice_probs(mod, tok, [runner._prompt_trackB_matched(it, False) for it in items], "14b:TB_fwd", bs=bs_p)
    tb_s = runner._batched_choice_probs(mod, tok, [runner._prompt_trackB_matched(it, True) for it in items], "14b:TB_swp", bs=bs_p)
    mono_recs = {it.query_id: {"trackA": _sym_choice(ta_f[i], ta_s[i]), "trackB": _sym_choice(tb_f[i], tb_s[i])} for i, it in enumerate(items)}

    a1 = runner._batched_yes_prob(mod, tok, [runner._p_ans(it.query, it.passages[0].header_free_text) for it in items], "14b:A1", bs=bs_s, max_len=1100)
    a2 = runner._batched_yes_prob(mod, tok, [runner._p_ans(it.query, it.passages[1].header_free_text) for it in items], "14b:A2", bs=bs_s, max_len=1100)
    kf = runner._batched_yes_prob(mod, tok, [runner._p_conflict_raw(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], "14b:K_raw_f", bs=bs_p)
    ks = runner._batched_yes_prob(mod, tok, [runner._p_conflict_raw(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], "14b:K_raw_s", bs=bs_p)
    cf_f = runner._batched_yes_prob(mod, tok, [runner._p_conflict_scoped(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], "14b:K_scp_f", bs=bs_p)
    cf_s = runner._batched_yes_prob(mod, tok, [runner._p_conflict_scoped(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], "14b:K_scp_s", bs=bs_p)
    sf = runner._batched_yes_prob(mod, tok, [runner._p_scope(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], "14b:S_f", bs=bs_p)
    ss = runner._batched_yes_prob(mod, tok, [runner._p_scope(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], "14b:S_s", bs=bs_p)
    t12 = runner._batched_yes_prob(mod, tok, [runner._p_supersede_dir(it.query, it.passages[0].header_free_text, it.passages[1].header_free_text) for it in items], "14b:T_12", bs=bs_p)
    t21 = runner._batched_yes_prob(mod, tok, [runner._p_supersede_dir(it.query, it.passages[1].header_free_text, it.passages[0].header_free_text) for it in items], "14b:T_21", bs=bs_p)

    factors = {}
    for i, it in enumerate(items):
        k_raw = math.sqrt(max(1e-6, kf[i]) * max(1e-6, ks[i]))
        k_scp = math.sqrt(max(1e-6, cf_f[i]) * max(1e-6, cf_s[i]))
        factors[it.query_id] = {
            "a1_llm": round(a1[i], 6),
            "a2_llm": round(a2[i], 6),
            "k_raw": round(k_raw, 6),
            "k_scoped": round(k_scp, 6),
            "delta_cf_llm": round(max(0.0, k_raw - k_scp) / (k_raw + 0.05), 6),
            "s_llm": round(math.sqrt(max(1e-6, sf[i]) * max(1e-6, ss[i])), 6),
            "t_12": round(t12[i], 6),
            "t_21": round(t21[i], 6),
            "t_llm": round(max(t12[i], t21[i]), 6),
            "sup_winner_idx": 0 if t12[i] >= t21[i] else 1,
        }
    del mod
    gc.collect()
    torch.cuda.empty_cache()

    out_p = out_dir / "v13_qwen25_14b_4bit.json"
    out_p.write_text(json.dumps({"model_id": mid, "mono": mono_recs, "factors": factors}, indent=2), encoding="utf-8")
    print(f"[14B DONE] {(time.time() - t0) / 60:.1f} min -> {out_p}", flush=True)
    return out_p


def run_topk_real_retrieval(out_dir: Path, bs_p: int = 8, bs_s: int = 16) -> Path:
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    items = _load_items(out_dir)
    orig_sigs = json.loads((out_dir / "v13_deberta_signals.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dom_pool: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for it in items:
        for p in it.passages:
            key = (it.domain.value, p.doc_id, p.header_free_text[:120])
            if key not in seen:
                seen.add(key)
                dom_pool[it.domain.value].append((p.doc_id, p.header_free_text))

    emb = SentenceTransformer("BAAI/bge-large-en-v1.5", device=device)
    q_vecs = emb.encode([it.query for it in items], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    dom_vecs = {dom: emb.encode([txt[:1200] for _, txt in plist], normalize_embeddings=True, batch_size=64, show_progress_bar=False) for dom, plist in dom_pool.items()}
    p0_vecs = emb.encode([it.passages[0].header_free_text[:1200] for it in items], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    p1_vecs = emb.encode([it.passages[1].header_free_text[:1200] for it in items], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    del emb
    gc.collect()
    torch.cuda.empty_cache()

    distractors: dict[str, list[tuple[str, str, float]]] = {}
    for i, it in enumerate(items):
        dom = it.domain.value
        picked_docs = {it.passages[0].doc_id, it.passages[1].doc_id}
        sims = dom_vecs[dom] @ q_vecs[i]
        picked = []
        for idx in np.argsort(-sims):
            did, txt = dom_pool[dom][int(idx)]
            if did in picked_docs:
                continue
            picked_docs.add(did)
            picked.append((did, txt, float(sims[idx])))
            if len(picked) == 4:
                break
        distractors[it.query_id] = picked

    qa_name = "deepset/deberta-v3-large-squad2"
    qa_tok = AutoTokenizer.from_pretrained(qa_name)
    qa_mod = AutoModelForQuestionAnswering.from_pretrained(qa_name).to(device).eval()

    def _qa_extract(question: str, context: str, _mod: Any = qa_mod) -> tuple[float, str]:
        enc = qa_tok(question, context[:1400], truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            out = _mod(**enc)
        st, en = out.start_logits[0].cpu().numpy(), out.end_logits[0].cpu().numpy()
        null_sc = float(st[0] + en[0])
        ctx_idxs = [k for k, s in enumerate(enc.sequence_ids(0)) if s == 1]
        if not ctx_idxs:
            return 0.0, ""
        c_s, c_e = ctx_idxs[0], ctx_idxs[-1]
        best_sc, bs_i, be_i = -1e9, c_s, c_s
        for s in range(c_s, c_e + 1):
            for e in range(s, min(c_e + 1, s + 35)):
                sc = float(st[s] + en[e])
                if sc > best_sc:
                    best_sc, bs_i, be_i = sc, s, e
        p_ans = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, best_sc - null_sc))))
        return float(p_ans), qa_tok.decode(enc["input_ids"][0][bs_i : be_i + 1], skip_special_tokens=True).strip()

    dis_qa = {it.query_id: [_qa_extract(it.query, txt) for _, txt, _ in distractors[it.query_id]] for it in items}
    orig_spans = {
        it.query_id: (_qa_extract(it.query, it.passages[0].header_free_text)[1], _qa_extract(it.query, it.passages[1].header_free_text)[1])
        for it in items
        if any(da > min(float(orig_sigs[it.query_id]["s_ans_1"]), float(orig_sigs[it.query_id]["s_ans_2"])) for da, _ in dis_qa[it.query_id])
    }
    del qa_mod
    gc.collect()
    torch.cuda.empty_cache()

    k_frontiers: dict[int, dict[str, str | None]] = {4: {}, 6: {}}
    k_stats: dict[str, dict[str, Any]] = {}
    unique_mod: dict[str, dict[str, Any]] = {}

    for k_val in (4, 6):
        n_chg, rec_all, rec_ans, bge_all, bge_ans, n_ans = 0, 0, 0, 0, 0, 0
        for i, it in enumerate(items):
            qid = it.query_id
            is_ans = it.conflict_type.value != "UNANSWERABLE"
            n_ans += int(is_ans)
            cands = [
                ("p0", it.passages[0].header_free_text, float(orig_sigs[qid]["s_ans_1"]), float(np.dot(p0_vecs[i], q_vecs[i])), orig_spans.get(qid, ("", ""))[0]),
                ("p1", it.passages[1].header_free_text, float(orig_sigs[qid]["s_ans_2"]), float(np.dot(p1_vecs[i], q_vecs[i])), orig_spans.get(qid, ("", ""))[1]),
            ]
            for j in range(k_val - 2):
                _, dtxt, dsim = distractors[qid][j]
                da, dspan = dis_qa[qid][j]
                cands.append((f"d{j}", dtxt, float(da), float(dsim), dspan))
            if {c[0] for c in sorted(cands, key=lambda x: -x[3])[:2]} == {"p0", "p1"}:
                bge_all += 1
                bge_ans += int(is_ans)
            sq_top2 = sorted(cands, key=lambda x: -x[2])[:2]
            if {c[0] for c in sq_top2} == {"p0", "p1"}:
                rec_all += 1
                rec_ans += int(is_ans)
                k_frontiers[k_val][qid] = None
            else:
                n_chg += 1
                pk = str((qid, sq_top2[0][0], sq_top2[1][0]))
                k_frontiers[k_val][qid] = pk
                unique_mod.setdefault(
                    pk,
                    {"it": it, "text_a": sq_top2[0][1], "text_b": sq_top2[1][1], "sa": sq_top2[0][2], "sb": sq_top2[1][2], "span_a": sq_top2[0][4], "span_b": sq_top2[1][4]},
                )
        k_stats[f"K={k_val}"] = {
            "n_changed": n_chg,
            "frontier_recall_all": round(rec_all / len(items), 3),
            "frontier_recall_non_unans": round(rec_ans / max(1, n_ans), 3),
            "bge_top2_recall_all": round(bge_all / len(items), 3),
            "bge_top2_recall_non_unans": round(bge_ans / max(1, n_ans), 3),
        }

    mod_keys = list(unique_mod.keys())
    mod_list = [unique_mod[k] for k in mod_keys]

    nli_name = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    nli_tok = AutoTokenizer.from_pretrained(nli_name)
    nli_mod = AutoModelForSequenceClassification.from_pretrained(nli_name).to(device).eval()
    id2lbl = {int(k): v.lower() for k, v in nli_mod.config.id2label.items()}
    c_idx = next(i for i, v in id2lbl.items() if "contra" in v)
    e_idx = next(i for i, v in id2lbl.items() if "entail" in v)

    def _nli_p(pairs: list[tuple[str, str]], tgt: int, _mod: Any = nli_mod) -> list[float]:
        out_p: list[float] = []
        for i in range(0, len(pairs), 32):
            ch = pairs[i : i + 32]
            enc = nli_tok([a for a, _ in ch], [b for _, b in ch], padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
            with torch.no_grad():
                out_p.extend(float(p) for p in torch.softmax(_mod(**enc).logits, dim=-1)[:, tgt].cpu().tolist())
        return out_p

    h_sup_12 = "Source 1 is a newer version, policy update, or statutory amendment that replaces or supersedes Source 2."
    h_sup_21 = "Source 2 is a newer version, policy update, or statutory amendment that replaces or supersedes Source 1."
    h_scope = "Source 1 and Source 2 state rules that apply to different countries, jurisdictions, software versions, or protocols."
    h_conf = "Source 1 and Source 2 directly contradict each other about the exact same rule, entity, or fact."

    raw_ab, raw_ba, pas_ab, pas_ba, hs12, hs21, hsc, hcf = [], [], [], [], [], [], [], []
    for r in mod_list:
        qtxt, t1, t2 = r["it"].query, r["text_a"], r["text_b"]
        c1 = f"For the question '{qtxt}', the answer is: {r['span_a'] or t1[:200]}"
        c2 = f"For the question '{qtxt}', the answer is: {r['span_b'] or t2[:200]}"
        raw_ab.append((c1, c2))
        raw_ba.append((c2, c1))
        pas_ab.append((t1[:420], t2[:420]))
        pas_ba.append((t2[:420], t1[:420]))
        prem = f"Query: {qtxt}\nSource 1: {t1[:320]}\nSource 2: {t2[:320]}"
        hs12.append((prem, h_sup_12))
        hs21.append((prem, h_sup_21))
        hsc.append((prem, h_scope))
        hcf.append((prem, h_conf))

    cab, cba = _nli_p(raw_ab, c_idx), _nli_p(raw_ba, c_idx)
    pab, pba = _nli_p(pas_ab, c_idx), _nli_p(pas_ba, c_idx)
    es12, es21 = _nli_p(hs12, e_idx), _nli_p(hs21, e_idx)
    esc, ecf = _nli_p(hsc, e_idx), _nli_p(hcf, e_idx)
    del nli_mod
    gc.collect()
    torch.cuda.empty_cache()

    fake_items = []
    for r in mod_list:
        it_c = copy.deepcopy(r["it"])
        it_c.passages[0].header_free_text = r["text_a"]
        it_c.passages[1].header_free_text = r["text_b"]
        fake_items.append(it_c)

    qmid = "Qwen/Qwen2.5-7B-Instruct"
    qtok = AutoTokenizer.from_pretrained(qmid, trust_remote_code=True)
    qtok.padding_side = "left"
    if qtok.pad_token is None:
        qtok.pad_token = qtok.eos_token
    qmod = AutoModelForCausalLM.from_pretrained(qmid, device_map="auto", dtype=torch.bfloat16, trust_remote_code=True).eval()

    ta_f = runner._batched_choice_probs(qmod, qtok, [runner._prompt_trackA_nodates(x, False) for x in fake_items], "topk:TA_f", bs=bs_p)
    ta_s = runner._batched_choice_probs(qmod, qtok, [runner._prompt_trackA_nodates(x, True) for x in fake_items], "topk:TA_s", bs=bs_p)
    a1 = runner._batched_yes_prob(qmod, qtok, [runner._p_ans(x.query, x.passages[0].header_free_text) for x in fake_items], "topk:A1", bs=bs_s, max_len=1100)
    a2 = runner._batched_yes_prob(qmod, qtok, [runner._p_ans(x.query, x.passages[1].header_free_text) for x in fake_items], "topk:A2", bs=bs_s, max_len=1100)
    kf = runner._batched_yes_prob(qmod, qtok, [runner._p_conflict_raw(x.query, x.passages[0].header_free_text, x.passages[1].header_free_text) for x in fake_items], "topk:K_f", bs=bs_p)
    ks = runner._batched_yes_prob(qmod, qtok, [runner._p_conflict_raw(x.query, x.passages[1].header_free_text, x.passages[0].header_free_text) for x in fake_items], "topk:K_s", bs=bs_p)
    cf_f = runner._batched_yes_prob(qmod, qtok, [runner._p_conflict_scoped(x.query, x.passages[0].header_free_text, x.passages[1].header_free_text) for x in fake_items], "topk:Kc_f", bs=bs_p)
    cf_s = runner._batched_yes_prob(qmod, qtok, [runner._p_conflict_scoped(x.query, x.passages[1].header_free_text, x.passages[0].header_free_text) for x in fake_items], "topk:Kc_s", bs=bs_p)
    sf = runner._batched_yes_prob(qmod, qtok, [runner._p_scope(x.query, x.passages[0].header_free_text, x.passages[1].header_free_text) for x in fake_items], "topk:S_f", bs=bs_p)
    ss = runner._batched_yes_prob(qmod, qtok, [runner._p_scope(x.query, x.passages[1].header_free_text, x.passages[0].header_free_text) for x in fake_items], "topk:S_s", bs=bs_p)
    t12 = runner._batched_yes_prob(qmod, qtok, [runner._p_supersede_dir(x.query, x.passages[0].header_free_text, x.passages[1].header_free_text) for x in fake_items], "topk:T12", bs=bs_p)
    t21 = runner._batched_yes_prob(qmod, qtok, [runner._p_supersede_dir(x.query, x.passages[1].header_free_text, x.passages[0].header_free_text) for x in fake_items], "topk:T21", bs=bs_p)
    del qmod
    gc.collect()
    torch.cuda.empty_cache()

    rescored = {}
    for i, pk in enumerate(mod_keys):
        r = mod_list[i]
        k_raw = math.sqrt(max(1e-6, kf[i]) * max(1e-6, ks[i]))
        k_scp = math.sqrt(max(1e-6, cf_f[i]) * max(1e-6, cf_s[i]))
        rescored[pk] = {
            "sigs": {
                "s_ans_1": round(r["sa"], 5),
                "s_ans_2": round(r["sb"], 5),
                "s_ans_max": round(max(r["sa"], r["sb"]), 5),
                "s_ans_min": round(min(r["sa"], r["sb"]), 5),
                "qf_claim_min": round(min(cab[i], cba[i]), 5),
                "qf_pass_min": round(min(pab[i], pba[i]), 5),
                "nli_h_scope": round(esc[i], 5),
                "nli_h_sup": round(max(es12[i], es21[i]), 5),
                "nli_h_conf": round(ecf[i], 5),
            },
            "mono_trackA": _sym_choice(ta_f[i], ta_s[i]),
            "factors": {
                "a1_llm": round(a1[i], 6),
                "a2_llm": round(a2[i], 6),
                "k_raw": round(k_raw, 6),
                "k_scoped": round(k_scp, 6),
                "delta_cf_llm": round(max(0.0, k_raw - k_scp) / (k_raw + 0.05), 6),
                "s_llm": round(math.sqrt(max(1e-6, sf[i]) * max(1e-6, ss[i])), 6),
                "t_12": round(t12[i], 6),
                "t_21": round(t21[i], 6),
                "t_llm": round(max(t12[i], t21[i]), 6),
                "sup_winner_idx": 0 if t12[i] >= t21[i] else 1,
            },
        }

    out_p = out_dir / "v13_topk_real_l4.json"
    out_p.write_text(json.dumps({"stats": k_stats, "K4_map": k_frontiers[4], "K6_map": k_frontiers[6], "rescored_pairs": rescored}, indent=2), encoding="utf-8")
    print(f"[TopK REAL DONE] {len(rescored)} pairs in {(time.time() - t0) / 60:.1f} min -> {out_p}", flush=True)
    return out_p


def main() -> None:
    parser = argparse.ArgumentParser(description="RealConflict-v1.3 L4 GPU Extension Extractor")
    parser.add_argument("--out-dir", type=Path, default=Path("results/realconflict_v13_final"))
    parser.add_argument("--stage", choices=("p0p1", "qwen14b", "topk", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("p0p1", "all"):
        run_p0p1_answers(args.out_dir)
    if args.stage in ("qwen14b", "all"):
        run_qwen14b_4bit(args.out_dir)
    if args.stage in ("topk", "all"):
        run_topk_real_retrieval(args.out_dir)


if __name__ == "__main__":
    main()
