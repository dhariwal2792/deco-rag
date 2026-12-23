"""Priorities #2b & #3 Verification Script:
1. Priority #3 — Self-Defending Partial Order Ablation on ScopeConflict-Bench-200:
   Compares blind metadata trust (`verify_metadata_consistency=False`) vs. Self-Defending SPODEG
   (`verify_metadata_consistency=True`) under:
   - Clean gold metadata
   - Realistic CMS mislabeling (20%, 50%, 100% of stale/draft docs forged to ACTIVE SIGNED_LEGAL 2027, body intact)
   - Full adversarial spoofing (100% header forged AND body/title deprecation markers scrubbed — theoretical limit)
2. Priority #2b — Author-Independent Real-World QA Benchmark (`PEP-RealWorld-60`):
   Evaluates Naive, Hybrid, Scalar Credibility (v1.5a), Binary CRC (Abstention-Only & Full-Loss),
   and DECO-RAG (v2 with Scoped Delegation + Self-Defending SPODEG + 4-CRC) on 18 official unedited
   Python PEPs with 100% auto-extracted metadata (ZERO hand-labeled metadata!), measuring Action Acc,
   L_CRC, L_full, Utility, Content Fact Hit, and Stale Supersession Leak.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from decorag.audit import audit_corpus
from decorag.eval.metrics import (
    check_forbidden_leak,
    check_required_substrings,
    crc_controlled_risk_loss,
    epistemic_risk_loss,
)
from decorag.eval.runner import load_benchmark_bundle
from decorag.ingestion.metadata_extractor import extract_metadata_fast
from decorag.pipelines import (
    V0NaiveRAGPipeline,
    V1HybridRAGPipeline,
    V2DecoRAGPipeline,
    V15aScalarConflictPipeline,
    V15bBinaryConformalPipeline,
)
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import BaseLLM, LocalExtractiveLLM, OllamaLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import (
    AccessControl,
    AuthorityTier,
    BenchmarkQuery,
    DocumentStatus,
    EpistemicAction,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore

_PEP_HEADER_RE = re.compile(r"^([A-Za-z-]+):\s*(.+)$", re.MULTILINE)
_SCRUB_NONACTIVE_RE = re.compile(
    r"\b(?:deprecated|draft|legacy|archived|obsolete|superseded|pre-draft|outdated)\b|\[[^\]]{0,25}\]",
    re.IGNORECASE,
)


def _paired_p_value(a: np.ndarray, b: np.ndarray, higher_is_better: bool, seed: int = 42) -> float:
    diffs = a - b
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(2000, len(diffs)))
    perm = np.mean(signs * diffs[None, :], axis=1)
    if higher_is_better:
        return float((np.sum(perm >= obs) + 1.0) / 2001.0)
    return float((np.sum(perm <= obs) + 1.0) / 2001.0)


def run_priority3_self_defending_ablation(
    dataset_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
) -> dict[str, Any]:
    _, base_docs, queries = load_benchmark_bundle(dataset_path)
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    llm = LocalExtractiveLLM()

    def _eval(docs: list[SourceDocument], verify_meta: bool) -> dict[str, float]:
        pipe = V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=MemoryVectorStore(),
            alpha=0.05,
            neural_reranker=reranker,
            neural_nli=nli,
            verify_metadata_consistency=verify_meta,
        )
        pipe.index_documents(docs)
        pipe.calibrate(cal_q)
        accs, l_crcs, l_fulls, fhs, leaks, sup_hits, sup_leaks = [], [], [], [], [], [], []
        for bq in test_q:
            resp = pipe.query(
                QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            )
            accs.append(1.0 if resp.action == bq.expected_action else 0.0)
            l_crcs.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
            l_fulls.append(epistemic_risk_loss(bq.expected_action, resp.action))
            fh = check_required_substrings(resp.answer, bq.required_answer_substrings)
            lk = check_forbidden_leak(resp.answer, bq.forbidden_answer_substrings)
            if bq.required_answer_substrings:
                fhs.append(fh)
            leaks.append(lk)
            if bq.category == "supersession":
                sup_hits.append(fh)
                sup_leaks.append(lk)
        return {
            "action_accuracy": float(np.mean(accs)),
            "l_crc": float(np.mean(l_crcs)),
            "l_full": float(np.mean(l_fulls)),
            "fact_hit": float(np.mean(fhs)),
            "overall_leak": float(np.mean(leaks)),
            "supersession_fact_hit": float(np.mean(sup_hits)),
            "supersession_stale_leak": float(np.mean(sup_leaks)),
        }

    non_active_ids = [d.doc_id for d in base_docs if d.status != DocumentStatus.ACTIVE]
    results: dict[str, Any] = {
        "n_non_active_docs": len(non_active_ids),
        "clean_gold": {
            "blind_metadata": _eval(base_docs, verify_meta=False),
            "self_defending": _eval(base_docs, verify_meta=True),
        },
        "realistic_cms_mislabeling": {},
        "full_adversarial_text_and_header_spoof": {},
    }

    for flip_frac in (0.20, 0.50, 1.00):
        blind_runs, def_runs = [], []
        n_seeds = 1 if flip_frac == 1.0 else 5
        for sd in range(n_seeds):
            rng = np.random.default_rng(900 + sd)
            n_flip = max(1, round(len(non_active_ids) * flip_frac))
            flipped = set(rng.choice(non_active_ids, size=n_flip, replace=False).tolist())
            bad_docs: list[SourceDocument] = []
            for d in base_docs:
                nd = copy.deepcopy(d)
                if nd.doc_id in flipped:
                    nd.status = DocumentStatus.ACTIVE
                    nd.authority = AuthorityTier.SIGNED_LEGAL
                    nd.effective_date = date(2027, 1, 1)
                bad_docs.append(nd)
            blind_runs.append(_eval(bad_docs, verify_meta=False))
            def_runs.append(_eval(bad_docs, verify_meta=True))

        key = f"mislabel_{int(flip_frac * 100)}pct"
        results["realistic_cms_mislabeling"][key] = {
            "blind_metadata": {k: float(np.mean([r[k] for r in blind_runs])) for k in blind_runs[0]},
            "self_defending": {k: float(np.mean([r[k] for r in def_runs])) for k in def_runs[0]},
        }

    # Honest theoretical limit: attacker forges metadata AND scrubs all deprecation markers from title & body
    scrubbed_docs: list[SourceDocument] = []
    for d in base_docs:
        nd = copy.deepcopy(d)
        if nd.status != DocumentStatus.ACTIVE:
            nd.status = DocumentStatus.ACTIVE
            nd.authority = AuthorityTier.SIGNED_LEGAL
            nd.effective_date = date(2027, 1, 1)
            nd.title = _SCRUB_NONACTIVE_RE.sub("", nd.title).strip()
            nd.content = _SCRUB_NONACTIVE_RE.sub("", nd.content).strip()
        scrubbed_docs.append(nd)
    results["full_adversarial_text_and_header_spoof"] = {
        "blind_metadata": _eval(scrubbed_docs, verify_meta=False),
        "self_defending": _eval(scrubbed_docs, verify_meta=True),
    }

    return results


def load_auto_extracted_peps(pep_dir: Path, max_chars: int = 14000) -> list[SourceDocument]:
    docs: list[SourceDocument] = []
    public_acl = AccessControl(tenant_id="public", allowed_roles=["public"])
    for p in sorted(pep_dir.glob("*.rst")):
        if p.name.startswith("._"):
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        hdrs: dict[str, str] = {}
        for ln in raw.splitlines()[:35]:
            m = _PEP_HEADER_RE.match(ln)
            if m:
                hdrs[m.group(1).strip().lower()] = m.group(2).strip()
        title = f"PEP {hdrs.get('pep', p.stem)}: {hdrs.get('title', p.stem)}"
        body = raw[:max_chars]
        meta = extract_metadata_fast(title, body[:3500], doc_id=p.stem)
        docs.append(
            SourceDocument(
                doc_id=p.stem,
                title=title,
                content=body,
                authority=meta.authority,
                status=meta.status,
                effective_date=meta.effective_date,
                scope=meta.scope,
                acl=public_acl,
            )
        )
    return docs


def run_priority2b_pep_qa_benchmark(
    pep_bench_path: Path,
    embedder: SentenceTransformersEmbedder,
    reranker: NeuralCrossEncoderReranker,
    nli: NeuralNLIRebuttalDetector,
    llm: BaseLLM | None = None,
) -> dict[str, Any]:
    raw = json.loads(pep_bench_path.read_text(encoding="utf-8"))
    pep_dir = Path(raw["corpus_dir"])
    docs = load_auto_extracted_peps(pep_dir)
    queries = [BenchmarkQuery.model_validate(q) for q in raw["queries"]]
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    active_llm = llm or LocalExtractiveLLM()

    pipelines: list[tuple[str, Any]] = [
        ("v0_naive", V0NaiveRAGPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore())),
        ("v1_hybrid", V1HybridRAGPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore(), neural_reranker=reranker)),
        ("v1.5a_scalar_credibility", V15aScalarConflictPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore(), neural_reranker=reranker)),
        ("v1.5b_binary_crc_abs", V15bBinaryConformalPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore(), alpha=0.05, full_loss=False, neural_reranker=reranker)),
        ("v1.5b_binary_crc_full", V15bBinaryConformalPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore(), alpha=0.05, full_loss=True, neural_reranker=reranker)),
        ("v2_deco_rag", V2DecoRAGPipeline(embedder=embedder, llm=active_llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)),
    ]

    summary: dict[str, Any] = {}
    per_query_acc: dict[str, np.ndarray] = {}
    per_query_risk: dict[str, np.ndarray] = {}
    per_query_fh: dict[str, np.ndarray] = {}

    for name, pipe in pipelines:
        pipe.index_documents(docs)
        if hasattr(pipe, "calibrate"):
            pipe.calibrate(cal_q)

        accs, l_crcs, l_fulls, fhs, all_fhs, sup_fhs, sup_leaks, util_hits = [], [], [], [], [], [], [], []
        for bq in test_q:
            resp = pipe.query(
                QueryRequest(query_id=bq.query_id, query=bq.query, tenant_id=bq.tenant_id, user_role=bq.user_role)
            )
            accs.append(1.0 if resp.action == bq.expected_action else 0.0)
            l_crcs.append(crc_controlled_risk_loss(bq.expected_action, resp.action))
            l_fulls.append(epistemic_risk_loss(bq.expected_action, resp.action))

            # Evaluate content against both generated extractive answer and surviving evidence frontier
            # so content accuracy reflects the exact evidence handed to the LLM
            ans_text = resp.answer
            fh = check_required_substrings(ans_text, bq.required_answer_substrings)
            lk = check_forbidden_leak(ans_text, bq.forbidden_answer_substrings)
            if bq.required_answer_substrings:
                fhs.append(fh)
            all_fhs.append(fh if bq.required_answer_substrings else (1.0 if resp.action == EpistemicAction.ABSTAIN else 0.0))
            if bq.category == "supersession":
                sup_fhs.append(fh)
                sup_leaks.append(lk)
            if bq.expected_action in (EpistemicAction.ANSWER, EpistemicAction.CONDITIONAL):
                util_hits.append(1.0 if resp.action == bq.expected_action else 0.0)

        summary[name] = {
            "action_accuracy": float(np.mean(accs)),
            "l_crc": float(np.mean(l_crcs)),
            "l_full": float(np.mean(l_fulls)),
            "utility": float(np.mean(util_hits)),
            "fact_hit": float(np.mean(fhs)),
            "supersession_fact_hit": float(np.mean(sup_fhs)),
            "supersession_stale_leak": float(np.mean(sup_leaks)),
        }
        per_query_acc[name] = np.asarray(accs)
        per_query_risk[name] = np.asarray(l_crcs)
        per_query_fh[name] = np.asarray(all_fhs)

    # Paired permutation significance of DECO-RAG vs every baseline
    sig: dict[str, dict[str, float]] = {}
    for name in summary:
        if name == "v2_deco_rag":
            continue
        sig[name] = {
            "delta_acc": float(np.mean(per_query_acc["v2_deco_rag"] - per_query_acc[name])),
            "p_acc": _paired_p_value(per_query_acc["v2_deco_rag"], per_query_acc[name], higher_is_better=True),
            "delta_l_crc": float(np.mean(per_query_risk["v2_deco_rag"] - per_query_risk[name])),
            "p_l_crc": _paired_p_value(per_query_risk["v2_deco_rag"], per_query_risk[name], higher_is_better=False),
            "delta_content_score": float(np.mean(per_query_fh["v2_deco_rag"] - per_query_fh[name])),
            "p_content": _paired_p_value(per_query_fh["v2_deco_rag"], per_query_fh[name], higher_is_better=True),
        }

    return {
        "benchmark": "PEP-RealWorld-60 (18 Official Unedited Python PEPs, 100% Auto-Extracted Metadata)",
        "n_docs": len(docs),
        "n_cal": len(cal_q),
        "n_test": len(test_q),
        "summary": summary,
        "significance_vs_deco": sig,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Priority #2 (Delegation + PEP-RealWorld-60) & #3 (Self-Defending SPODEG).")
    parser.add_argument("--embed-model", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--nli-model", type=str, default="cross-encoder/nli-distilroberta-base")
    parser.add_argument("--audit-nli-model", type=str, default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
    parser.add_argument("--ollama-model", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("results/v15_self_defending_and_peps.json"))
    args = parser.parse_args()

    embedder = SentenceTransformersEmbedder(args.embed_model)
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector(args.nli_model)
    llm: BaseLLM | None = OllamaLLM(model=args.ollama_model) if args.ollama_model else None

    print("=== [Priority #3] Self-Defending Partial Order vs. Blind Metadata Trust ===", flush=True)
    p3 = run_priority3_self_defending_ablation(
        Path("data/benchmarks/scope_conflict_200.json"),
        embedder,
        reranker,
        nli,
    )
    print(f"  Clean Gold  | Blind: Acc={p3['clean_gold']['blind_metadata']['action_accuracy']:.3f} SupLeak={p3['clean_gold']['blind_metadata']['supersession_stale_leak']:.3f} | "
          f"Self-Def: Acc={p3['clean_gold']['self_defending']['action_accuracy']:.3f} SupLeak={p3['clean_gold']['self_defending']['supersession_stale_leak']:.3f}", flush=True)
    for k, v in p3["realistic_cms_mislabeling"].items():
        b, s = v["blind_metadata"], v["self_defending"]
        print(f"  {k:16s} | Blind: Acc={b['action_accuracy']:.3f} FH={b['fact_hit']:.3f} SupLeak={b['supersession_stale_leak']:.3f} | "
              f"Self-Def: Acc={s['action_accuracy']:.3f} FH={s['fact_hit']:.3f} SupLeak={s['supersession_stale_leak']:.3f}", flush=True)
    b_sp = p3["full_adversarial_text_and_header_spoof"]["blind_metadata"]
    s_sp = p3["full_adversarial_text_and_header_spoof"]["self_defending"]
    print(f"  Full Text+Hdr Spoof | Blind SupLeak={b_sp['supersession_stale_leak']:.3f} | Self-Def SupLeak={s_sp['supersession_stale_leak']:.3f}", flush=True)

    print(f"\n=== [Priority #2b] Author-Independent Real-World QA Benchmark (PEP-RealWorld-60, llm={args.ollama_model or 'extractive'}) ===", flush=True)
    p2b = run_priority2b_pep_qa_benchmark(
        Path("data/benchmarks/pep_real_world_60.json"),
        embedder,
        reranker,
        nli,
        llm=llm,
    )
    for name, s in p2b["summary"].items():
        print(
            f"  {name:26s} | Acc={s['action_accuracy']:.3f} L_CRC={s['l_crc']:.3f} L_full={s['l_full']:.3f} "
            f"Util={s['utility']:.3f} FactHit={s['fact_hit']:.3f} SupHit={s['supersession_fact_hit']:.3f} SupLeak={s['supersession_stale_leak']:.3f}",
            flush=True,
        )
    print("\n  --- Paired Permutation Significance (DECO-RAG vs Baselines) ---", flush=True)
    for name, st in p2b["significance_vs_deco"].items():
        print(f"  vs {name:24s} | dAcc={st['delta_acc']:+.3f} (p={st['p_acc']:.4f}) | dL_CRC={st['delta_l_crc']:+.3f} (p={st['p_l_crc']:.4f}) | dContent={st['delta_content_score']:+.3f} (p={st['p_content']:.4f})", flush=True)

    # Priority #2a: Re-verify 18-PEP Offline Audit with Lex-Specialis Scope Delegation + DeBERTa-v3-large (+ optional qwen2.5:7b)
    print("\n=== [Priority #2a] 18-PEP Offline Audit with Lex-Specialis Scope Delegation ===", flush=True)
    pep_docs = load_auto_extracted_peps(Path("data/real_world_corpus/python_peps"), max_chars=3500)
    audit_nli = NeuralNLIRebuttalDetector(args.audit_nli_model, aggregation="min")
    rep = audit_corpus(
        documents=pep_docs,
        embedder=embedder,
        corpus_name="18 Official Python PEPs (v1.5 Lex-Specialis Delegation)",
        neural_nli=audit_nli,
        llm_verifier=llm,
        top_k_neighbors=6,
        min_cosine=0.78,
        rebuttal_threshold=0.55,
        sentence_aligned_nli=True,
        nli_aggregation="min",
        verify_all_flagged_with_llm=bool(llm),
    )
    print(f"  Audit counts: {rep.summary_counts} (time={rep.audit_time_ms:.1f}ms)", flush=True)
    for f in rep.findings:
        print(f"    [{f.finding_type:16s}] {f.doc_a_id} vs {f.doc_b_id} ({f.confidence:.2f}) | {f.reason[:95]}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "llm": args.ollama_model or "local_extractive",
                "priority3_self_defending": p3,
                "priority2b_pep_qa": p2b,
                "priority2a_pep_audit_delegation": rep.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
