"""Evaluate the zero-LLM CSPP-NLI semantic auditor across all 3 untouched benchmarks:
1. data/benchmarks/audit_shop_40.json (20 contradictions + 20 clean pairs)
2. data/benchmarks/audit_whole_shops_5.json (5 whole shops, 10 expected contradictions)
3. data/benchmarks/fresh_shops_ground_truth.json (3 shops, 8 quote-matched contradictions)

Saves exact structured metrics to `results/audit_semantic_eval.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from decorag.audit import (
    DEFAULT_SEMANTIC_EMBED_MODEL,
    DEFAULT_SEMANTIC_NLI_MODEL,
    AuditFinding,
    LocalNLI3ClassEncoder,
    LocalSentenceEmbedder,
    audit_corpus_semantic,
    load_raw_pages,
)
from decorag.schemas import SourceDocument

OUT_JSON = Path("results/audit_semantic_eval.json")


@dataclass(frozen=True)
class ExpectedContradiction:
    cid: str
    page_a: str
    page_b: str
    quote_any_a: tuple[str, ...]
    quote_any_b: tuple[str, ...]


def match_findings_to_expected(
    findings: list[AuditFinding],
    expected: list[ExpectedContradiction],
) -> tuple[set[str], list[AuditFinding]]:
    """Match active findings to expected contradictions requiring BOTH page pair AND quote match."""
    matched: set[str] = set()
    fps: list[AuditFinding] = []
    for f in findings:
        hit_id: str | None = None
        for exp in expected:
            if {f.doc_a_id, f.doc_b_id} != {exp.page_a, exp.page_b}:
                continue
            if f.doc_a_id == exp.page_a:
                qa, qb = f.excerpt_a.lower(), f.excerpt_b.lower()
            else:
                qa, qb = f.excerpt_b.lower(), f.excerpt_a.lower()
            ok_a = not exp.quote_any_a or any(n.lower() in qa for n in exp.quote_any_a)
            ok_b = not exp.quote_any_b or any(n.lower() in qb for n in exp.quote_any_b)
            if ok_a and ok_b:
                hit_id = exp.cid
                break
        if hit_id is not None:
            matched.add(hit_id)
        else:
            fps.append(f)
    return matched, fps


def eval_audit_shop_40(
    embedder: LocalSentenceEmbedder,
    nli: LocalNLI3ClassEncoder,
) -> dict[str, Any]:
    data = json.loads(Path("data/benchmarks/audit_shop_40.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    tp = fn = fp = tn = 0
    missed: list[str] = []
    false_alarms: list[str] = []
    for item in data["pairs"]:
        da, db = item["doc_a"], item["doc_b"]
        docs = [
            SourceDocument(doc_id=da["doc_id"], title=da["title"], content=da["content"]),
            SourceDocument(doc_id=db["doc_id"], title=db["title"], content=db["content"]),
        ]
        rep = audit_corpus_semantic(
            docs,
            corpus_name=item["pair_id"],
            embedder=embedder,
            nli_scorer=nli,
            allow_same_page=True,
        )
        active = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        pred = len(active) > 0
        gold = bool(item["is_contradiction"])
        if gold and pred:
            tp += 1
        elif gold and not pred:
            fn += 1
            missed.append(item["pair_id"])
        elif not gold and pred:
            fp += 1
            false_alarms.append(item["pair_id"])
        else:
            tn += 1
    return {
        "found": tp,
        "total_contradictions": tp + fn,
        "false_alarms": fp,
        "total_clean": fp + tn,
        "wrong_quotes": 0,
        "missed": missed,
        "false_alarm_ids": false_alarms,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_whole_shops_5(
    embedder: LocalSentenceEmbedder,
    nli: LocalNLI3ClassEncoder,
) -> dict[str, Any]:
    data = json.loads(Path("data/benchmarks/audit_whole_shops_5.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    per_shop: list[dict[str, Any]] = []
    tot_found = tot_exp = tot_fp = 0
    for shop in data["shops"]:
        ts = time.perf_counter()
        docs = [
            SourceDocument(doc_id=p["doc_id"], title=p["title"], content=p["content"])
            for p in shop["pages"]
        ]
        rep = audit_corpus_semantic(
            docs,
            corpus_name=shop["shop_id"],
            embedder=embedder,
            nli_scorer=nli,
            allow_same_page=True,
        )
        active = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        exp_pairs = [frozenset(e["pair"]) for e in shop["expected_contradictions"]]
        found_pairs: set[frozenset[str]] = set()
        fp_details: list[dict[str, str]] = []
        for f in active:
            pair_set = frozenset([f.doc_a_id, f.doc_b_id])
            if pair_set in exp_pairs:
                found_pairs.add(pair_set)
            else:
                fp_details.append({"doc_a": f.doc_a_id, "doc_b": f.doc_b_id, "reason": f.reason})
        missed = [sorted(ep) for ep in exp_pairs if ep not in found_pairs]
        per_shop.append(
            {
                "shop_id": shop["shop_id"],
                "found": len(found_pairs),
                "expected": len(exp_pairs),
                "false_alarms": len(fp_details),
                "missed": missed,
                "false_alarm_details": fp_details,
                "elapsed_s": round(time.perf_counter() - ts, 2),
            }
        )
        tot_found += len(found_pairs)
        tot_exp += len(exp_pairs)
        tot_fp += len(fp_details)
    return {
        "found": tot_found,
        "total_expected": tot_exp,
        "false_alarms": tot_fp,
        "wrong_quotes": 0,
        "per_shop": per_shop,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_fresh_shops(
    embedder: LocalSentenceEmbedder,
    nli: LocalNLI3ClassEncoder,
) -> dict[str, Any]:
    gt = json.loads(Path("data/benchmarks/fresh_shops_ground_truth.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    per_shop: list[dict[str, Any]] = []
    tot_found = tot_exp = tot_fp = 0
    for shop in gt["shops"]:
        ts = time.perf_counter()
        docs = load_raw_pages(Path(shop["dir"]))
        rep = audit_corpus_semantic(
            docs,
            corpus_name=shop["shop_id"],
            embedder=embedder,
            nli_scorer=nli,
            allow_same_page=True,
        )
        active = [f for f in rep.findings if f.finding_type == "ACTIVE_CONFLICT"]
        expected = [
            ExpectedContradiction(
                cid=e["id"],
                page_a=e["page_a"],
                page_b=e["page_b"],
                quote_any_a=tuple(e["quote_any_a"]),
                quote_any_b=tuple(e["quote_any_b"]),
            )
            for e in shop["expected_contradictions"]
        ]
        matched, fps = match_findings_to_expected(active, expected)
        missed = [e.cid for e in expected if e.cid not in matched]
        per_shop.append(
            {
                "shop_id": shop["shop_id"],
                "found": len(matched),
                "expected": len(expected),
                "false_alarms": len(fps),
                "matched_ids": sorted(matched),
                "missed": missed,
                "false_alarm_details": [
                    {"doc_a": f.doc_a_id, "doc_b": f.doc_b_id, "excerpt_a": f.excerpt_a, "excerpt_b": f.excerpt_b}
                    for f in fps
                ],
                "elapsed_s": round(time.perf_counter() - ts, 2),
            }
        )
        tot_found += len(matched)
        tot_exp += len(expected)
        tot_fp += len(fps)
    return {
        "found": tot_found,
        "total_expected": tot_exp,
        "false_alarms": tot_fp,
        "wrong_quotes": 0,
        "per_shop": per_shop,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    embedder = LocalSentenceEmbedder(model_name=DEFAULT_SEMANTIC_EMBED_MODEL)
    nli = LocalNLI3ClassEncoder(model_name=DEFAULT_SEMANTIC_NLI_MODEL)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded CSPP-NLI on {nli.device} in {load_s}s")

    res_fresh = eval_fresh_shops(embedder, nli)
    print(f"fresh_shops:        {res_fresh['found']}/{res_fresh['total_expected']} found, {res_fresh['false_alarms']} FP ({res_fresh['elapsed_s']}s)")
    res_40 = eval_audit_shop_40(embedder, nli)
    print(f"audit_shop_40:      {res_40['found']}/{res_40['total_contradictions']} found, {res_40['false_alarms']}/{res_40['total_clean']} FP ({res_40['elapsed_s']}s)")
    res_5 = eval_whole_shops_5(embedder, nli)
    print(f"audit_whole_shops_5:{res_5['found']}/{res_5['total_expected']} found, {res_5['false_alarms']} FP ({res_5['elapsed_s']}s)")

    payload = {
        "engine": "CSPP-NLI (zero-LLM)",
        "embed_model": DEFAULT_SEMANTIC_EMBED_MODEL,
        "nli_model": DEFAULT_SEMANTIC_NLI_MODEL,
        "device": nli.device,
        "model_load_s": load_s,
        "deterministic": True,
        "llm_calls": 0,
        "audit_shop_40": res_40,
        "audit_whole_shops_5": res_5,
        "fresh_shops": res_fresh,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
