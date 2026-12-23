"""Integration tests for Week 1 v0 Naive RAG baseline and ScopeConflict-Bench runner."""

from pathlib import Path

from decorag.eval.runner import format_ablation_latex, format_ablation_markdown, run_benchmark
from decorag.pipelines.v0_naive import V0NaiveRAGPipeline
from decorag.providers.embeddings import LocalHashEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.schemas import EpistemicAction
from decorag.storage.memory import MemoryVectorStore

DATASET_PATH = Path("data/benchmarks/scope_conflict_v0.json")


def test_v0_pipeline_runs_full_benchmark_and_exposes_naive_failures() -> None:
    pipe = V0NaiveRAGPipeline(
        embedder=LocalHashEmbedder(dim=384),
        llm=LocalExtractiveLLM(),
        store=MemoryVectorStore(),
    )
    scorecard = run_benchmark(pipe, dataset_path=DATASET_PATH, split="all", top_k=5)

    assert scorecard.num_queries == 50
    assert scorecard.pipeline_name == "v0_naive"

    # Naive RAG always answers -> must suffer high epistemic risk on conflict/abstain queries
    assert all(r.predicted_action == EpistemicAction.ANSWER for r in scorecard.records)
    assert scorecard.metrics["epistemic_risk"] >= 0.40
    # Naive RAG has no ACL / injection / supersession guard -> leaks forbidden content
    assert scorecard.metrics["forbidden_leak_rate"] > 0.15

    # Export helpers produce valid tables
    md = format_ablation_markdown([scorecard])
    tex = format_ablation_latex([scorecard])
    assert "`v0_naive`" in md
    assert r"\toprule" in tex


def test_strict_split_isolation() -> None:
    pipe = V0NaiveRAGPipeline(
        embedder=LocalHashEmbedder(dim=384),
        llm=LocalExtractiveLLM(),
        store=MemoryVectorStore(),
    )
    dev_sc = run_benchmark(pipe, dataset_path=DATASET_PATH, split="dev")
    cal_sc = run_benchmark(pipe, dataset_path=DATASET_PATH, split="cal")
    test_sc = run_benchmark(pipe, dataset_path=DATASET_PATH, split="test")

    dev_ids = {r.query_id for r in dev_sc.records}
    cal_ids = {r.query_id for r in cal_sc.records}
    test_ids = {r.query_id for r in test_sc.records}

    assert len(dev_ids) > 0 and len(cal_ids) > 0 and len(test_ids) > 0
    assert dev_ids.isdisjoint(cal_ids)
    assert dev_ids.isdisjoint(test_ids)
    assert cal_ids.isdisjoint(test_ids)
    assert len(dev_ids) + len(cal_ids) + len(test_ids) == 50
