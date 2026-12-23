"""Real-World External Validation (Python PEPs Corpus + Auto-Extracted & Mislabeled Metadata Benchmarks).

1. Downloads 16 real, unedited public Python PEPs directly from python/peps on GitHub
   (including real superseded specs, real PEP 563 vs PEP 649 annotation conflict, and
   real version-scoped Python 3.11/3.12/3.13 release schedules).
2. Runs `extract_metadata_fast` (zero hand-labeled metadata) and `decorag audit` across
   these real external documents, saving JSON + Markdown + HTML client reports.
3. Benchmarks DECO-RAG on `ScopeConflict-Bench-200` (test=100) under:
   - Gold metadata
   - 100% Auto-extracted metadata (from raw title + text, stripping all gold labels first!)
   - Mislabeled metadata (10% and 20% of deprecated/draft docs wrongly marked ACTIVE + high authority)
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from decorag.audit import audit_corpus, render_audit_html, render_audit_markdown
from decorag.eval.metrics import crc_controlled_risk_loss, epistemic_risk_loss
from decorag.eval.runner import load_benchmark_bundle
from decorag.ingestion.metadata_extractor import extract_metadata_fast
from decorag.pipelines import V2DecoRAGPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EpistemicAction,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore

# Real public Python PEPs spanning supersession, active conflict/transition, and version-scoped schedules
PEP_NUMBERS = [
    "0008",  # Style Guide for Python Code (Active)
    "0302",  # New Import Hooks (Final/Superseded by 451)
    "0386",  # Changing the version comparison module (Superseded by 440)
    "0387",  # Backwards Compatibility Policy (Active)
    "0440",  # Version Identification and Dependency Specification (Active)
    "0451",  # A ModuleSpec Type for the Import System (Final)
    "0484",  # Type Hints (Final)
    "0517",  # A build-system independent format for source trees (Final)
    "0518",  # Specifying Minimum Build System Requirements (Final)
    "0563",  # Postponed Evaluation of Annotations (Superseded by 649/749)
    "0585",  # Type Hinting Generics In Standard Collections (Final)
    "0602",  # Annual Release Cycle for Python (Active)
    "0604",  # Allow writing union types as X | Y (Final)
    "0621",  # Storing project metadata in pyproject.toml (Final)
    "0649",  # Deferred Evaluation Of Annotations Using Descriptors (Accepted/Final)
    "0664",  # Python 3.11 Release Schedule (Active, Python 3.11)
    "0693",  # Python 3.12 Release Schedule (Active, Python 3.12)
    "0719",  # Python 3.13 Release Schedule (Active, Python 3.13)
]

_PEP_HEADER_RE = re.compile(r"^([A-Za-z-]+):\s*(.+)$", re.MULTILINE)


def download_real_peps(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for num in PEP_NUMBERS:
        target = out_dir / f"pep-{num}.rst"
        if not target.exists():
            url = f"https://raw.githubusercontent.com/python/peps/main/peps/pep-{num}.rst"
            resp = httpx.get(url, timeout=30.0, follow_redirects=True)
            resp.raise_for_status()
            target.write_text(resp.text, encoding="utf-8")
        paths.append(target)
    return paths


def parse_pep_headers(raw_text: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw_text.splitlines()[:35]:
        m = _PEP_HEADER_RE.match(line)
        if m:
            headers[m.group(1).strip().lower()] = m.group(2).strip()
    return headers


def run_real_pep_audit(
    pep_dir: Path,
    embedder: SentenceTransformersEmbedder,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    paths = download_real_peps(pep_dir)
    docs: list[SourceDocument] = []
    status_matches = 0
    total_checked = 0
    extraction_rows: list[dict[str, Any]] = []

    for p in paths:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        hdr = parse_pep_headers(raw)
        title = f"PEP {hdr.get('pep', p.stem)}: {hdr.get('title', p.stem)}"
        # Feed raw PEP header + abstract/first 3500 chars into our zero-LLM auto-extractor!
        excerpt = raw[:3500]
        meta = extract_metadata_fast(title, excerpt, doc_id=p.stem)

        # Ground-truth lifecycle check directly from official PEP Status header
        official_status = hdr.get("status", "").lower()
        gt_dep = official_status in ("superseded", "withdrawn", "rejected")
        gt_draft = official_status in ("draft", "provisional", "deferred")
        gt_status = DocumentStatus.DEPRECATED if gt_dep else (DocumentStatus.DRAFT if gt_draft else DocumentStatus.ACTIVE)
        total_checked += 1
        if meta.status == gt_status:
            status_matches += 1

        docs.append(
            SourceDocument(
                doc_id=p.stem,
                title=title,
                content=excerpt,
                authority=meta.authority,
                status=meta.status,
                effective_date=meta.effective_date,
                scope=meta.scope,
            )
        )
        extraction_rows.append(
            {
                "doc_id": p.stem,
                "title": title,
                "official_pep_status": hdr.get("status", ""),
                "extracted_status": meta.status.value,
                "status_match": meta.status == gt_status,
                "extracted_authority": meta.authority.name,
                "extracted_date": meta.effective_date.isoformat(),
                "extracted_scope": meta.scope.model_dump(exclude_none=True),
            }
        )

    report = audit_corpus(
        documents=docs,
        embedder=embedder,
        corpus_name="Official Python PEPs (python/peps, 18 unedited documents)",
        neural_nli=nli,
        top_k_neighbors=6,
        min_cosine=0.78,
        rebuttal_threshold=0.55,
    )

    out_dir = Path("results/real_world_pep_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "audit_report.md").write_text(render_audit_markdown(report), encoding="utf-8")
    (out_dir / "audit_report.html").write_text(render_audit_html(report), encoding="utf-8")

    return {
        "n_peps": len(docs),
        "auto_status_extraction_accuracy": status_matches / max(1, total_checked),
        "extraction_rows": extraction_rows,
        "audit_summary": report.summary_counts,
        "audit_time_ms": report.audit_time_ms,
        "top_findings": [
            {
                "id": f.finding_id,
                "type": f.finding_type,
                "severity": f.severity,
                "pair": f"{f.doc_a_id} vs {f.doc_b_id}",
                "score": f.confidence,
                "reason": f.reason,
            }
            for f in report.findings[:12]
        ],
    }


def run_auto_and_mislabeled_metadata_benchmark(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    """Benchmark Gold vs. 100% Auto-Extracted vs. Mislabeled Metadata on ScopeConflict-Bench-200."""
    _, gold_docs, queries = load_benchmark_bundle(dataset_path)
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    llm = LocalExtractiveLLM()

    def _eval_docs(docs: list[SourceDocument]) -> dict[str, float]:
        pipe = V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=MemoryVectorStore(),
            alpha=0.05,
            neural_reranker=reranker,
            neural_nli=nli,
        )
        pipe.index_documents(docs)
        pipe.calibrate(cal_q)
        preds = []
        for bq in test_q:
            resp = pipe.query(
                QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            )
            preds.append((bq.expected_action, resp.action))
        acc = float(np.mean([1.0 if y == p else 0.0 for y, p in preds]))
        l_crc = float(np.mean([crc_controlled_risk_loss(y, p) for y, p in preds]))
        l_full = float(np.mean([epistemic_risk_loss(y, p) for y, p in preds]))
        ans_gt = [(y, p) for y, p in preds if y in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL)]
        util = sum(1.0 for y, p in ans_gt if y == p) / max(1, len(ans_gt))
        return {"action_accuracy": acc, "l_crc_risk": l_crc, "l_full_risk": l_full, "selective_utility": util}

    # 1. Gold metadata
    gold_res = _eval_docs(gold_docs)

    # 2. 100% Auto-extracted metadata (strip ALL gold metadata and re-extract purely from title + content!)
    auto_docs: list[SourceDocument] = []
    st_hit, au_hit, sc_hit = 0, 0, 0
    for d in gold_docs:
        m = extract_metadata_fast(d.title, d.content, doc_id=d.doc_id)
        st_hit += int(m.status == d.status)
        au_hit += int(m.authority == d.authority)
        sc_hit += int(m.scope == d.scope)
        auto_docs.append(
            SourceDocument(
                doc_id=d.doc_id,
                title=d.title,
                content=d.content,
                authority=m.authority,
                status=m.status,
                effective_date=m.effective_date,
                scope=m.scope,
                acl=d.acl,
            )
        )
    auto_res = _eval_docs(auto_docs)
    auto_res["status_extract_acc"] = st_hit / len(gold_docs)
    auto_res["authority_extract_acc"] = au_hit / len(gold_docs)
    auto_res["scope_extract_acc"] = sc_hit / len(gold_docs)

    # 3. Adversarial mislabeled metadata (flip 20% and 50% of deprecated/draft docs -> ACTIVE + SIGNED_LEGAL!)
    mislabeled_results: dict[str, Any] = {}
    non_active_ids = [d.doc_id for d in gold_docs if d.status != DocumentStatus.ACTIVE]
    for flip_frac in (0.20, 0.50):
        accs, l_crcs, l_fulls, utils = [], [], [], []
        for s in range(5):
            rng = np.random.default_rng(900 + s)
            n_flip = max(1, round(len(non_active_ids) * flip_frac))
            flipped = set(rng.choice(non_active_ids, size=n_flip, replace=False).tolist())
            bad_docs = []
            for d in gold_docs:
                nd = copy.deepcopy(d)
                if nd.doc_id in flipped:
                    nd.status = DocumentStatus.ACTIVE
                    nd.authority = AuthorityTier.SIGNED_LEGAL
                bad_docs.append(nd)
            r = _eval_docs(bad_docs)
            accs.append(r["action_accuracy"])
            l_crcs.append(r["l_crc_risk"])
            l_fulls.append(r["l_full_risk"])
            utils.append(r["selective_utility"])
        mislabeled_results[f"flip_{int(flip_frac*100)}pct_stale_to_active_legal"] = {
            "n_flipped_docs": n_flip,
            "action_accuracy_mean": float(np.mean(accs)),
            "action_accuracy_std": float(np.std(accs)),
            "l_crc_risk_mean": float(np.mean(l_crcs)),
            "l_full_risk_mean": float(np.mean(l_fulls)),
            "selective_utility_mean": float(np.mean(utils)),
        }

    return {
        "gold_metadata": gold_res,
        "auto_extracted_metadata": auto_res,
        "adversarial_mislabeled_metadata": mislabeled_results,
    }


def main() -> None:
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")

    print("=== 1. Real External Unedited Public Corpus: Official Python PEPs (python/peps) ===", flush=True)
    pep_res = run_real_pep_audit(Path("data/real_world_corpus/python_peps"), embedder, nli)
    print(f"Downloaded & audited {pep_res['n_peps']} official Python PEPs in {pep_res['audit_time_ms']:.1f} ms")
    print(f"Auto status extraction accuracy vs official PEP headers: {pep_res['auto_status_extraction_accuracy']:.3f}")
    print("Audit counts:", pep_res["audit_summary"])
    for f in pep_res["top_findings"]:
        print(f"  {f['id']} [{f['severity']}] {f['type']:16s} | {f['pair']:24s} | score={f['score']:.2f} | {f['reason']}")

    print("\n=== 2. Auto-Extracted vs. Gold vs. Adversarial Mislabeled Metadata ===", flush=True)
    meta_res = run_auto_and_mislabeled_metadata_benchmark(
        Path("data/benchmarks/scope_conflict_200.json"), embedder, reranker, nli
    )
    print(json.dumps(meta_res, indent=2))

    out_path = Path("results/real_world_validation.json")
    out_path.write_text(json.dumps({"python_peps_audit": pep_res, "metadata_stress": meta_res}, indent=2), encoding="utf-8")
    print(f"\nSaved real-world validation -> {out_path}")


if __name__ == "__main__":
    main()
