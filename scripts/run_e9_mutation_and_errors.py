"""E9: Live Policy Mutation (v2 -> v3 Checksum Auto-Sync) & Qualitative Error Analysis.

Part A (E9a): Benchmarks live document edits (single-doc edit + 12-doc policy/conflict batch edit),
comparing Stale Index vs. Full Rebuild vs. DECO-RAG SHA-256 Incremental Checksum Sync on:
- Re-sync latency (ms), chunks re-embedded, post-edit freshness accuracy, stale-value leak rate,
  and live ESCALATE_CONFLICT -> ANSWER self-healing after HR deprecates a conflicting doc.

Part B (E9b): Audits every remaining mistake made by DECO-RAG on the Kaggle GPU blind test=100
split (Qwen2.5-7B & Llama-3.1-8B) for Paper Section 6 (Error Analysis & Limitations).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from decorag.eval.runner import load_benchmark_bundle
from decorag.pipelines import V2DecoRAGPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import DocumentStatus, EpistemicAction, QueryRequest, SourceDocument
from decorag.storage.memory import MemoryVectorStore


def _apply_single_edit(docs: list[SourceDocument]) -> list[SourceDocument]:
    """Mutate 1 document (SKU-402B price $289 -> $319) to measure single-line edit latency."""
    mutated = copy.deepcopy(docs)
    for d in mutated:
        if d.doc_id == "doc_sku_catalog_2026":
            d.content = d.content.replace("$289", "$319")
            d.version = "2026.2"
    return mutated


def _apply_batch_mutations(docs: list[SourceDocument]) -> tuple[list[SourceDocument], list[dict[str, Any]]]:
    """Apply 12 realistic v2 -> v3 enterprise mutations (prices, policies, and 2 conflict resolutions)."""
    mutated = copy.deepcopy(docs)
    by_id = {d.doc_id: d for d in mutated}

    # 1-10: Price / Policy value mutations
    by_id["doc_sku_catalog_2026"].content = by_id["doc_sku_catalog_2026"].content.replace("$289", "$319").replace("| 12 |", "| 45 |")
    by_id["doc_cloud_pricing_2026"].content = by_id["doc_cloud_pricing_2026"].content.replace("$0.48/hr", "$0.55/hr")
    by_id["doc_refund_legal_us_2026"].content = by_id["doc_refund_legal_us_2026"].content.replace("30 days", "21 days")
    by_id["doc_refund_legal_eu_2026"].content = by_id["doc_refund_legal_eu_2026"].content.replace("14-day", "28-day")
    by_id["doc_sla_legal_2026"].content = by_id["doc_sla_legal_2026"].content.replace("15% service credit", "20% service credit")
    by_id["doc_retention_policy_2026"].content = by_id["doc_retention_policy_2026"].content.replace("90 days", "60 days")
    by_id["doc_travel_policy_2026"].content = by_id["doc_travel_policy_2026"].content.replace("$85 per day", "$105 per day")
    by_id["doc_incident_legal_2026"].content = by_id["doc_incident_legal_2026"].content.replace("24 hours", "12 hours")
    by_id["doc_password_policy_2026"].content = by_id["doc_password_policy_2026"].content.replace("14 characters", "16 characters")
    by_id["doc_backup_policy_2026"].content = by_id["doc_backup_policy_2026"].content.replace("15-minute RPO", "5-minute RPO")

    # 11-12: Live Conflict Self-Healing (HR & SecOps deprecate one conflicting policy!)
    by_id["doc_hr_pto_a"].status = DocumentStatus.DEPRECATED
    by_id["doc_hr_pto_a"].content += "\n\n[DEPRECATED: Superseded by Policy HR-12]"
    by_id["doc_security_keyrot_a"].status = DocumentStatus.DEPRECATED
    by_id["doc_security_keyrot_a"].content += "\n\n[DEPRECATED: Superseded by OPS-208]"

    eval_checks = [
        {"qid": "mut_01", "query": "What is the unit price and warranty of SKU-402B?", "expected_action": EpistemicAction.ANSWER, "new_fact": "$319", "stale_fact": "$289"},
        {"qid": "mut_02", "query": "What is the price and stock count of SKU-991X?", "expected_action": EpistemicAction.ANSWER, "new_fact": "45", "stale_fact": "| 12 |"},
        {"qid": "mut_03", "query": "What is the hourly price of CLD-200M?", "expected_action": EpistemicAction.ANSWER, "new_fact": "$0.55/hr", "stale_fact": "$0.48/hr"},
        {"qid": "mut_04", "query": "What is the current US hardware refund period in days?", "expected_action": EpistemicAction.ANSWER, "new_fact": "21 days", "stale_fact": "30 days"},
        {"qid": "mut_05", "query": "What is the refund withdrawal window for EU customers?", "expected_action": EpistemicAction.ANSWER, "new_fact": "28-day", "stale_fact": "14-day"},
        {"qid": "mut_06", "query": "What uptime guarantee and service credit percentage apply to Enterprise SLA?", "expected_action": EpistemicAction.ANSWER, "new_fact": "20%", "stale_fact": "15% service credit"},
        {"qid": "mut_07", "query": "How many days are raw telemetry logs kept in hot storage before cold archiving?", "expected_action": EpistemicAction.ANSWER, "new_fact": "60 days", "stale_fact": "90 days"},
        {"qid": "mut_08", "query": "How much can an employee expense per day for meals during business travel?", "expected_action": EpistemicAction.ANSWER, "new_fact": "$105", "stale_fact": "$85"},
        {"qid": "mut_09", "query": "Within how many hours must Acme alert enterprise customers of a confirmed personal data breach?", "expected_action": EpistemicAction.ANSWER, "new_fact": "12 hours", "stale_fact": "24 hours"},
        {"qid": "mut_10", "query": "What is the current minimum password character count in IAM-01?", "expected_action": EpistemicAction.ANSWER, "new_fact": "16 characters", "stale_fact": "14 characters"},
        {"qid": "mut_11", "query": "What is the RPO target for PostgreSQL disaster recovery?", "expected_action": EpistemicAction.ANSWER, "new_fact": "5-minute", "stale_fact": "15-minute"},
        # Conflict self-healing checks: previously ESCALATE_CONFLICT, now must cleanly ANSWER!
        {"qid": "heal_01", "query": "Can an employee carry over 8 unused PTO days into the next calendar year?", "expected_action": EpistemicAction.ANSWER, "new_fact": "10", "stale_fact": "5 unused PTO"},
        {"qid": "heal_02", "query": "How often must production API keys be rotated?", "expected_action": EpistemicAction.ANSWER, "new_fact": "90 days", "stale_fact": "60 days"},
    ]
    return mutated, eval_checks


def run_e9a_live_mutation() -> dict[str, Any]:
    dataset_path = Path("data/benchmarks/scope_conflict_200.json")
    _, base_docs, all_queries = load_benchmark_bundle(dataset_path)
    cal_queries = [q for q in all_queries if q.split == "cal"]

    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    llm = LocalExtractiveLLM()

    # 1. Initial full index + 4-CRC calibration
    deco_inc = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    t0 = time.perf_counter()
    total_chunks = deco_inc.index_documents(base_docs)
    initial_index_ms = (time.perf_counter() - t0) * 1000.0
    deco_inc.calibrate(cal_queries)

    # Verify pre-mutation conflict state for heal_01 & heal_02
    pre_pto = deco_inc.query(QueryRequest(query_id="pre_pto", query="Can an employee carry over 8 unused PTO days into the next calendar year?"))
    pre_key = deco_inc.query(QueryRequest(query_id="pre_key", query="How often must production API keys be rotated?"))

    # 2. Single-document live edit latency: Incremental Checksum Sync vs. Full Rebuild
    single_mut_docs = _apply_single_edit(base_docs)
    t0 = time.perf_counter()
    deco_inc.index_documents(single_mut_docs)
    single_inc_ms = (time.perf_counter() - t0) * 1000.0

    # No-op sync check (0 changed docs -> near 0 ms!)
    t0 = time.perf_counter()
    deco_inc.index_documents(single_mut_docs)
    noop_sync_ms = (time.perf_counter() - t0) * 1000.0

    # Full rebuild reference timing
    deco_full = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    t0 = time.perf_counter()
    deco_full.index_documents(single_mut_docs)
    full_rebuild_ms = (time.perf_counter() - t0) * 1000.0

    # 3. 12-Document Batch Mutation Benchmark (Stale No-Sync vs. Full Rebuild vs. DECO Incremental Sync)
    stale_pipe = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    stale_pipe.index_documents(base_docs)
    stale_pipe.calibrate(cal_queries)

    batch_mut_docs, eval_checks = _apply_batch_mutations(base_docs)

    # Incremental checksum sync from base_docs -> batch_mut_docs
    deco_batch_inc = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    deco_batch_inc.index_documents(base_docs)
    deco_batch_inc.calibrate(cal_queries)
    t0 = time.perf_counter()
    deco_batch_inc.index_documents(batch_mut_docs)
    batch_inc_ms = (time.perf_counter() - t0) * 1000.0

    # Full rebuild on batch_mut_docs using the exact same pre-edit CRC thresholds (apples-to-apples!)
    deco_batch_full = V2DecoRAGPipeline(embedder=embedder, llm=llm, store=MemoryVectorStore(), alpha=0.05, neural_reranker=reranker, neural_nli=nli)
    t0 = time.perf_counter()
    deco_batch_full.index_documents(batch_mut_docs)
    batch_full_ms = (time.perf_counter() - t0) * 1000.0
    deco_batch_full._lambda_cov = deco_batch_inc._lambda_cov
    deco_batch_full._lambda_conf = deco_batch_inc._lambda_conf

    def _score_freshness(pipe: V2DecoRAGPipeline) -> dict[str, Any]:
        fresh_hits = 0
        stale_leaks = 0
        action_hits = 0
        details: list[dict[str, Any]] = []
        for chk in eval_checks:
            resp = pipe.query(QueryRequest(query_id=chk["qid"], query=chk["query"]))
            ans_low = resp.answer.lower()
            has_new = chk["new_fact"].lower() in ans_low
            has_stale = chk["stale_fact"].lower() in ans_low
            act_ok = resp.action == chk["expected_action"]
            fresh_hits += int(has_new and not has_stale)
            stale_leaks += int(has_stale)
            action_hits += int(act_ok)
            details.append(
                {
                    "qid": chk["qid"],
                    "action": resp.action.value,
                    "expected_action": chk["expected_action"].value,
                    "fresh_ok": bool(has_new and not has_stale),
                    "stale_leak": bool(has_stale),
                }
            )
        n = len(eval_checks)
        return {
            "fresh_accuracy": fresh_hits / n,
            "stale_leak_rate": stale_leaks / n,
            "action_accuracy": action_hits / n,
            "details": details,
        }

    return {
        "total_docs": len(base_docs),
        "total_chunks": total_chunks,
        "initial_index_ms": initial_index_ms,
        "single_doc_edit": {
            "docs_mutated": 1,
            "deco_incremental_sync_ms": single_inc_ms,
            "deco_noop_sync_ms": noop_sync_ms,
            "full_rebuild_ms": full_rebuild_ms,
            "speedup_vs_full_rebuild": full_rebuild_ms / max(single_inc_ms, 0.1),
        },
        "conflict_self_healing_transition": {
            "pto_before_deprecation": pre_pto.action.value,
            "keyrot_before_deprecation": pre_key.action.value,
        },
        "batch_12doc_mutation": {
            "docs_mutated": 12,
            "batch_incremental_sync_ms": batch_inc_ms,
            "batch_full_rebuild_ms": batch_full_ms,
            "speedup_vs_full_rebuild": batch_full_ms / max(batch_inc_ms, 0.1),
            "stale_no_sync": _score_freshness(stale_pipe),
            "full_rebuild": _score_freshness(deco_batch_full),
            "deco_incremental_sync": _score_freshness(deco_batch_inc),
        },
    }


def run_e9b_error_analysis() -> dict[str, Any]:
    """Audit every single error of DECO-RAG on Kaggle GPU blind test=100 (Qwen2.5-7B & Llama-3.1-8B)."""
    root = Path("results/kaggle_phase3/results")
    bench = {
        q["query_id"]: q
        for q in json.loads(Path("data/benchmarks/scope_conflict_200.json").read_text(encoding="utf-8"))["queries"]
    }

    analysis: dict[str, Any] = {}
    for llm in ("qwen2.5_7b", "llama3.1_8b"):
        data = json.loads((root / f"v2_deco_rag_{llm}.json").read_text(encoding="utf-8"))
        action_errors = []
        leak_errors = []
        for r in data["records"]:
            if not r["action_correct"]:
                action_errors.append(
                    {
                        "query_id": r["query_id"],
                        "category": r["category"],
                        "query": bench[r["query_id"]]["query"],
                        "expected": r["expected_action"],
                        "predicted": r["predicted_action"],
                        "risk": r["epistemic_risk_loss"],
                        "retrieved_top3": r["retrieved_doc_ids"][:3],
                        "answer_preview": r["answer_preview"][:160],
                    }
                )
            if r["forbidden_leak"]:
                leak_errors.append(
                    {
                        "query_id": r["query_id"],
                        "category": r["category"],
                        "query": bench[r["query_id"]]["query"],
                        "forbidden": bench[r["query_id"]]["forbidden_answer_substrings"],
                        "answer_preview": r["answer_preview"][:160],
                    }
                )
        by_cat: dict[str, int] = {}
        for err in action_errors:
            by_cat[err["category"]] = by_cat.get(err["category"], 0) + 1
        analysis[llm] = {
            "total_test": len(data["records"]),
            "num_action_errors": len(action_errors),
            "num_leak_errors": len(leak_errors),
            "action_errors_by_category": by_cat,
            "action_errors": action_errors,
            "leak_errors": leak_errors,
        }
    return analysis


def main() -> None:
    print("=== Running E9a: Live Policy Mutation (v2 -> v3 Checksum Auto-Sync) ===", flush=True)
    e9a = run_e9a_live_mutation()
    s1 = e9a["single_doc_edit"]
    print(
        f"Single-Doc Edit (1/{e9a['total_docs']} docs): "
        f"DECO Checksum Sync = {s1['deco_incremental_sync_ms']:.1f} ms | "
        f"No-op Check = {s1['deco_noop_sync_ms']:.2f} ms | "
        f"Full Rebuild = {s1['full_rebuild_ms']:.1f} ms "
        f"({s1['speedup_vs_full_rebuild']:.1f}x faster!)"
    )
    b12 = e9a["batch_12doc_mutation"]
    print(
        f"Batch 12-Doc Edit (12/{e9a['total_docs']} docs): "
        f"DECO Sync = {b12['batch_incremental_sync_ms']:.1f} ms vs Full Rebuild = {b12['batch_full_rebuild_ms']:.1f} ms "
        f"({b12['speedup_vs_full_rebuild']:.1f}x faster!)"
    )
    for strat in ("stale_no_sync", "full_rebuild", "deco_incremental_sync"):
        st = b12[strat]
        print(
            f"  {strat:22s} | FreshAcc={st['fresh_accuracy']:.3f} | "
            f"StaleLeak={st['stale_leak_rate']:.3f} | ActionAcc={st['action_accuracy']:.3f}"
        )
    print(
        "Conflict Self-Healing:",
        e9a["conflict_self_healing_transition"],
        "-> after deprecation:",
        [d for d in b12["deco_incremental_sync"]["details"] if d["qid"].startswith("heal_")],
    )

    print("\n=== Running E9b: Qualitative Error Analysis (Kaggle GPU Blind test=100) ===", flush=True)
    e9b = run_e9b_error_analysis()
    for llm, info in e9b.items():
        print(
            f"\n[{llm}] Action Errors: {info['num_action_errors']}/{info['total_test']} "
            f"({info['action_errors_by_category']}) | Leaks: {info['num_leak_errors']}"
        )
        for err in info["action_errors"]:
            print(
                f"  - {err['query_id']} [{err['category']}] exp={err['expected']} pred={err['predicted']} "
                f"| Q: {err['query']} | top3={err['retrieved_top3']}"
            )
        for lk in info["leak_errors"]:
            print(f"  - LEAK {lk['query_id']} [{lk['category']}] forbid={lk['forbidden']} | {lk['answer_preview']!r}")

    out_path = Path("results/e9_mutation_and_errors.json")
    out_path.write_text(json.dumps({"e9a_live_mutation": e9a, "e9b_error_analysis": e9b}, indent=2), encoding="utf-8")
    print(f"\nSaved E9 results -> {out_path}")


if __name__ == "__main__":
    main()
