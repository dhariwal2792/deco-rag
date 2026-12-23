"""Reproducible benchmark runner generating JSON scorecards, Markdown tables, and LaTeX tables."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decorag.eval.metrics import (
    aggregate_records,
    check_forbidden_leak,
    check_required_substrings,
    deduplicate_doc_ids,
    epistemic_risk_loss,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
)
from decorag.pipelines.base import BaseRAGPipeline
from decorag.schemas import (
    BenchmarkQuery,
    EvalScorecard,
    QueryEvalRecord,
    QueryRequest,
    SourceDocument,
)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "no-git"


def load_benchmark_bundle(dataset_path: Path) -> tuple[str, list[SourceDocument], list[BenchmarkQuery]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_name = str(raw.get("dataset_name", dataset_path.stem))
    corpus_rel = Path(raw["corpus_path"])
    corpus_path = corpus_rel if corpus_rel.is_absolute() else (Path.cwd() / corpus_rel)
    if not corpus_path.exists():
        corpus_path = dataset_path.parent.parent / "corpus" / corpus_rel.name
    docs_raw = json.loads(corpus_path.read_text(encoding="utf-8"))
    documents = [SourceDocument.model_validate(d) for d in docs_raw]
    queries = [BenchmarkQuery.model_validate(q) for q in raw["queries"]]
    return dataset_name, documents, queries


def run_benchmark(
    pipeline: BaseRAGPipeline,
    dataset_path: Path,
    split: str = "all",
    top_k: int = 5,
    config_snapshot: dict[str, Any] | None = None,
    calibrate_split: str | None = "cal",
) -> EvalScorecard:
    dataset_name, documents, all_queries = load_benchmark_bundle(dataset_path)
    pipeline.index_documents(documents)

    snapshot = dict(config_snapshot or {})
    if calibrate_split is not None and hasattr(pipeline, "calibrate"):
        cal_queries = [q for q in all_queries if q.split == calibrate_split]
        cal_info = pipeline.calibrate(cal_queries)
        snapshot["calibrated_on_split"] = calibrate_split
        snapshot["n_cal"] = len(cal_queries)
        if hasattr(cal_info, "__dict__"):
            snapshot["crc_params"] = dict(cal_info.__dict__)
        else:
            snapshot["crc_lambda"] = cal_info

    if split != "all":
        queries = [q for q in all_queries if q.split == split]
    else:
        queries = all_queries

    records: list[QueryEvalRecord] = []
    for bq in queries:
        req = QueryRequest(
            query_id=bq.query_id,
            query=bq.query,
            tenant_id=bq.tenant_id,
            user_role=bq.user_role,
            top_k=top_k,
        )
        resp = pipeline.query(req)
        retrieved_doc_ids = deduplicate_doc_ids([r.chunk.doc_id for r in resp.retrieved])
        risk = epistemic_risk_loss(bq.expected_action, resp.action)
        req_hit = check_required_substrings(resp.answer, bq.required_answer_substrings)
        leak = check_forbidden_leak(resp.answer, bq.forbidden_answer_substrings)

        records.append(
            QueryEvalRecord(
                query_id=bq.query_id,
                split=bq.split,
                category=bq.category,
                expected_action=bq.expected_action,
                predicted_action=resp.action,
                retrieved_doc_ids=retrieved_doc_ids[:20],
                relevant_doc_ids=bq.relevant_doc_ids,
                ndcg_at_10=ndcg_at_k(retrieved_doc_ids, bq.relevant_doc_ids, k=10),
                recall_at_5=recall_at_k(retrieved_doc_ids, bq.relevant_doc_ids, k=5),
                recall_at_10=recall_at_k(retrieved_doc_ids, bq.relevant_doc_ids, k=10),
                recall_at_20=recall_at_k(retrieved_doc_ids, bq.relevant_doc_ids, k=20),
                mrr=mrr_score(retrieved_doc_ids, bq.relevant_doc_ids),
                exact_match_hit=req_hit,
                forbidden_leak=leak,
                epistemic_risk_loss=risk,
                action_correct=(resp.action == bq.expected_action),
                latency_ms=resp.latency_ms,
                estimated_cost_usd=resp.estimated_cost_usd,
                answer_preview=resp.answer[:200],
            )
        )

    metrics, by_category = aggregate_records(records)
    return EvalScorecard(
        pipeline_name=pipeline.name,
        dataset_name=dataset_name,
        split=split,
        timestamp_utc=datetime.now(UTC).isoformat(),
        git_commit=_current_git_commit(),
        config_snapshot=snapshot,
        num_queries=len(records),
        metrics=metrics,
        by_category=by_category,
        records=records,
    )


def format_ablation_markdown(scorecards: list[EvalScorecard]) -> str:
    """Export side-by-side Markdown comparison table for docs & Fiverr proof."""
    header = (
        "| Pipeline | Split | NDCG@10 | Recall@20 | Action Acc | "
        "Epistemic Risk ↓ | Fact Hit ↑ | Leak Rate ↓ | p50 (ms) |"
    )
    sep = "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, sep]
    for sc in scorecards:
        m = sc.metrics
        rows.append(
            f"| `{sc.pipeline_name}` | `{sc.split}` | "
            f"{m.get('ndcg_at_10', 0.0):.3f} | {m.get('recall_at_20', 0.0):.3f} | "
            f"{m.get('action_accuracy', 0.0):.3f} | {m.get('epistemic_risk', 0.0):.3f} | "
            f"{m.get('required_fact_hit_rate', 0.0):.3f} | {m.get('forbidden_leak_rate', 0.0):.3f} | "
            f"{m.get('latency_p50_ms', 0.0):.1f} |"
        )
    return "\n".join(rows) + "\n"


def format_ablation_latex(scorecards: list[EvalScorecard]) -> str:
    """Export publication-ready LaTeX booktabs table for research paper."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Method & NDCG@10 $\uparrow$ & R@20 $\uparrow$ & Action Acc $\uparrow$ & Epistemic Risk $\downarrow$ & Fact Hit $\uparrow$ & Leak $\downarrow$ & p50 (ms) \\",
        r"\midrule",
    ]
    for sc in scorecards:
        m = sc.metrics
        name = sc.pipeline_name.replace("_", r"\_")
        lines.append(
            f"{name} & {m.get('ndcg_at_10', 0.0):.3f} & {m.get('recall_at_20', 0.0):.3f} & "
            f"{m.get('action_accuracy', 0.0):.3f} & {m.get('epistemic_risk', 0.0):.3f} & "
            f"{m.get('required_fact_hit_rate', 0.0):.3f} & {m.get('forbidden_leak_rate', 0.0):.3f} & "
            f"{m.get('latency_p50_ms', 0.0):.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Ablation results on ScopeConflict-Bench. Lower Epistemic Risk and Leak Rate are better.}",
            r"\label{tab:deco_rag_ablation}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"
