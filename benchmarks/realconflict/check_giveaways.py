"""Automated shortcut/giveaway detector for RealConflict datasets (Task 2D).

Within every domain that contains ACTIVE_CONFLICT items, evaluates document-component-
grouped cross-validation ROC-AUC for predicting ACTIVE_CONFLICT vs. non-ACTIVE_CONFLICT
using each of three isolated surface feature families:
  1. start_end_formatting  (prefix/suffix character n-grams + structural start/end cues)
  2. passage_length        (min/max/sum/diff/ratio of char & word lengths)
  3. word_overlap          (token Jaccard, 4-gram Jaccard, SequenceMatcher ratio, diff counts)

Pass criterion (Phase 2D): every reliable domain's AUROC across all three feature families
must be <= 0.65 (domains with < 15 non-conflict items, such as wikipedia_matched when
unaugmented, are flagged as low-sample/unreliable alongside their raw AUROC).

Usage:
    python -m benchmarks.realconflict.check_giveaways results/realconflict_v14_final/v14_full.jsonl
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

AUROC_LIMIT = 0.65
MIN_NEGATIVES_RELIABLE = 15


def _base_doc_key(p: dict[str, Any]) -> str:
    doc_id = str(p.get("doc_id") or "")
    # Collapse published/erratum/version suffixes of the same RFC into one document group
    m = re.match(r"^(rfc_\d+)(?:_.*)?$", doc_id, re.I)
    if m:
        return m.group(1).lower()
    return doc_id.lower()


def _item_doc_components(items: list[dict[str, Any]]) -> list[int]:
    """Union-Find connected components over shared base document IDs."""
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    doc_to_first: dict[str, int] = {}
    for idx, it in enumerate(items):
        for p in it.get("passages", []):
            key = _base_doc_key(p)
            if not key:
                continue
            if key in doc_to_first:
                union(idx, doc_to_first[key])
            else:
                doc_to_first[key] = idx

    roots = {}
    out = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        out.append(roots[r])
    return out


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _char_ngrams(text: str, n: int = 4) -> set[str]:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _struct_start_end_features(t: str) -> list[float]:
    s = t.strip()
    head = s[:80]
    tail = s[-80:]
    return [
        float(bool(re.match(r"^(?:Technical|Specification|RFC\s+\d+)", head, re.I))),
        float(bool(re.match(r"^(?:Section\s+)?\d+(?:\.\d+)*[\.\s:]", head))),
        float(bool(re.match(r"^[A-Z][a-z]+ [A-Z]", head))),
        float(bool(re.match(r"^[\"'(\[]", head))),
        float(s.endswith(".")),
        float(s.endswith(":")),
        float(s.endswith('"') or s.endswith("'")),
        float(bool(re.search(r"Section\s+\d+", head, re.I))),
        float(bool(re.search(r"(?:Rationale|Explanation):", s))),
        float(s.count("\n")),
        float(len(head.split())),
        float(len(tail.split())),
        float(head.count(":")),
        float(head.count("(")),
    ]


def _length_features(items: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for it in items:
        p0 = it["passages"][0]["header_free_text"]
        p1 = it["passages"][1]["header_free_text"]
        c0, c1 = len(p0), len(p1)
        w0, w1 = len(_words(p0)), len(_words(p1))
        lo_c, hi_c = min(c0, c1), max(c0, c1)
        lo_w, hi_w = min(w0, w1), max(w0, w1)
        rows.append(
            [
                lo_c,
                hi_c,
                hi_c - lo_c,
                lo_c / max(1, hi_c),
                c0 + c1,
                lo_w,
                hi_w,
                hi_w - lo_w,
                lo_w / max(1, hi_w),
            ]
        )
    return np.asarray(rows, dtype=float)


def _overlap_features(items: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for it in items:
        p0 = it["passages"][0]["header_free_text"]
        p1 = it["passages"][1]["header_free_text"]
        w0, w1 = set(_words(p0)), set(_words(p1))
        tok_jacc = len(w0 & w1) / max(1, len(w0 | w1))
        tok_sym_diff = len(w0 ^ w1)
        tok_sym_ratio = tok_sym_diff / max(1, len(w0 | w1))
        g0, g1 = _char_ngrams(p0, 4), _char_ngrams(p1, 4)
        c4_jacc = len(g0 & g1) / max(1, len(g0 | g1))
        seq_ratio = difflib.SequenceMatcher(None, p0.lower(), p1.lower()).ratio()
        # Content words (>= 4 chars)
        cw0 = {w for w in w0 if len(w) >= 4}
        cw1 = {w for w in w1 if len(w) >= 4}
        cw_jacc = len(cw0 & cw1) / max(1, len(cw0 | cw1))
        # Numeric token overlap
        n0 = set(re.findall(r"\b\d+(?:\.\d+)?\b", p0))
        n1 = set(re.findall(r"\b\d+(?:\.\d+)?\b", p1))
        num_jacc = len(n0 & n1) / max(1, len(n0 | n1)) if (n0 or n1) else 0.0
        rows.append([tok_jacc, tok_sym_diff, tok_sym_ratio, c4_jacc, seq_ratio, cw_jacc, num_jacc])
    return np.asarray(rows, dtype=float)


def _oof_auc_tabular(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int) -> dict[str, float]:
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_lr = np.zeros(len(y), dtype=float)
    oof_rf = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y, groups):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X[tr])
        Xte = scaler.transform(X[te])
        lr = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
        lr.fit(Xtr, y[tr])
        oof_lr[te] = lr.predict_proba(Xte)[:, 1]

        rf = RandomForestClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=4, class_weight="balanced", random_state=42
        )
        rf.fit(X[tr], y[tr])
        oof_rf[te] = rf.predict_proba(X[te])[:, 1]
    auc_lr = float(roc_auc_score(y, oof_lr))
    auc_rf = float(roc_auc_score(y, oof_rf))
    return {"logreg": round(auc_lr, 4), "rf_d3": round(auc_rf, 4), "max": round(max(auc_lr, auc_rf), 4)}


def _oof_auc_start_end(items: list[dict[str, Any]], y: np.ndarray, groups: np.ndarray, n_splits: int) -> dict[str, float]:
    # Order-invariant symmetric start/end snippets + structural start/end features
    start_texts = []
    end_texts = []
    struct_rows = []
    for it in items:
        p0 = it["passages"][0]["header_free_text"].strip()
        p1 = it["passages"][1]["header_free_text"].strip()
        start_texts.append(f"{p0[:60]} ||| {p1[:60]}")
        end_texts.append(f"{p0[-60:]} ||| {p1[-60:]}")
        f0 = np.asarray(_struct_start_end_features(p0), dtype=float)
        f1 = np.asarray(_struct_start_end_features(p1), dtype=float)
        # Symmetric min/max/sum across the two passages
        struct_rows.append(np.concatenate([np.minimum(f0, f1), np.maximum(f0, f1), f0 + f1]))
    X_struct = np.asarray(struct_rows, dtype=float)

    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof_ngram = np.zeros(len(y), dtype=float)
    oof_struct = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X_struct, y, groups):
        # Fit char n-gram vectorizers strictly on train fold
        v_start = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=3000, min_df=2)
        v_end = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=3000, min_df=2)
        tr_s = [start_texts[i] for i in tr]
        te_s = [start_texts[i] for i in te]
        tr_e = [end_texts[i] for i in tr]
        te_e = [end_texts[i] for i in te]
        from scipy.sparse import hstack

        Xtr_ng = hstack([v_start.fit_transform(tr_s), v_end.fit_transform(tr_e)])
        Xte_ng = hstack([v_start.transform(te_s), v_end.transform(te_e)])
        lr_ng = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
        lr_ng.fit(Xtr_ng, y[tr])
        oof_ngram[te] = lr_ng.predict_proba(Xte_ng)[:, 1]

        scaler = StandardScaler()
        Xtr_st = scaler.fit_transform(X_struct[tr])
        Xte_st = scaler.transform(X_struct[te])
        lr_st = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
        lr_st.fit(Xtr_st, y[tr])
        oof_struct[te] = lr_st.predict_proba(Xte_st)[:, 1]

    auc_ng = float(roc_auc_score(y, oof_ngram))
    auc_st = float(roc_auc_score(y, oof_struct))
    return {
        "char_ngram_logreg": round(auc_ng, 4),
        "struct_logreg": round(auc_st, 4),
        "max": round(max(auc_ng, auc_st), 4),
    }


def evaluate_giveaways(jsonl_path: Path, auroc_limit: float = AUROC_LIMIT) -> dict[str, Any]:
    items = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_dom[it["domain"]].append(it)

    report: dict[str, Any] = {
        "dataset": str(jsonl_path),
        "n_total": len(items),
        "auroc_limit": auroc_limit,
        "domains": {},
        "all_reliable_pass": True,
    }

    for dom in sorted(by_dom.keys()):
        ditems = by_dom[dom]
        y = np.asarray([1 if it["conflict_type"] == "ACTIVE_CONFLICT" else 0 for it in ditems], dtype=int)
        n_pos = int(y.sum())
        n_neg = int((1 - y).sum())
        if n_pos == 0:
            continue

        groups = np.asarray(_item_doc_components(ditems))
        pos_groups = len(set(groups[y == 1]))
        neg_groups = len(set(groups[y == 0]))
        n_splits = min(5, pos_groups, neg_groups)
        reliable = n_neg >= MIN_NEGATIVES_RELIABLE and n_pos >= 5 and n_splits >= 3

        if n_splits < 2:
            report["domains"][dom] = {
                "n_items": len(ditems),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "n_groups": len(set(groups)),
                "reliable": False,
                "note": "Too few document groups for grouped CV",
            }
            continue

        fmt_res = _oof_auc_start_end(ditems, y, groups, n_splits)
        len_res = _oof_auc_tabular(_length_features(ditems), y, groups, n_splits)
        ovl_res = _oof_auc_tabular(_overlap_features(ditems), y, groups, n_splits)

        passed = (
            fmt_res["max"] <= auroc_limit
            and len_res["max"] <= auroc_limit
            and ovl_res["max"] <= auroc_limit
        )
        if reliable and not passed:
            report["all_reliable_pass"] = False

        report["domains"][dom] = {
            "n_items": len(ditems),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_groups": int(len(set(groups))),
            "n_splits": int(n_splits),
            "reliable": reliable,
            "start_end_formatting": fmt_res,
            "passage_length": len_res,
            "word_overlap": ovl_res,
            "pass": passed,
        }
        if not reliable:
            report["domains"][dom]["note"] = (
                f"Low non-conflict sample size (n_neg={n_neg} < {MIN_NEGATIVES_RELIABLE}); AUROC unreliable"
            )

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Check surface giveaways for ACTIVE_CONFLICT per domain.")
    parser.add_argument("jsonl", type=Path, help="Path to RealConflict JSONL file")
    parser.add_argument("--limit", type=float, default=AUROC_LIMIT, help="Max allowed AUROC (default 0.65)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    rep = evaluate_giveaways(args.jsonl, auroc_limit=args.limit)
    print(f"=== GIVEAWAY CHECK ({args.jsonl}, n={rep['n_total']}, limit <= {args.limit:.2f}) ===")
    for dom, d in rep["domains"].items():
        rel_tag = "RELIABLE" if d["reliable"] else "UNRELIABLE (low n_neg)"
        status = "PASS" if d.get("pass") else "FAIL"
        print(
            f"\n[{dom}] n={d['n_items']} (pos={d['n_pos']}, neg={d['n_neg']}, groups={d['n_groups']}, "
            f"folds={d.get('n_splits')}) — {rel_tag} — {status}"
        )
        if "start_end_formatting" in d:
            print(f"  start_end_formatting : {d['start_end_formatting']}")
            print(f"  passage_length       : {d['passage_length']}")
            print(f"  word_overlap         : {d['word_overlap']}")
        if "note" in d:
            print(f"  note: {d['note']}")

    print(f"\nOVERALL (all reliable domains <= {args.limit:.2f}): {'PASS' if rep['all_reliable_pass'] else 'FAIL'}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0 if rep["all_reliable_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
