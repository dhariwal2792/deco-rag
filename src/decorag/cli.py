"""CLI entrypoints for DECO-RAG pipelines, neural blind shootouts, significance tests, and BEIR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from decorag.audit import (
    DEFAULT_MAX_INPUT_CHARS,
    LLMAuditError,
    audit_corpus,
    audit_corpus_llm,
    edit_audit_report,
    is_website_url,
    load_audit_directory,
    load_audit_report,
    load_llm_audit_config,
    load_raw_pages_for_llm,
    load_website_url,
    render_audit_client_html,
    render_audit_html,
    render_audit_markdown,
    render_audit_summary,
)
from decorag.config import get_settings
from decorag.eval.beir_bench import run_beir_benchmark, run_beir_scifact_benchmark
from decorag.eval.runner import format_ablation_latex, format_ablation_markdown, run_benchmark
from decorag.eval.significance import paired_bootstrap_test
from decorag.ingestion.metadata_extractor import load_raw_directory
from decorag.pipelines import (
    BaseRAGPipeline,
    V0NaiveRAGPipeline,
    V1HybridRAGPipeline,
    V2DecoRAGPipeline,
    V15aScalarConflictPipeline,
    V15bBinaryConformalPipeline,
    V15cLLMJudgeConflictPipeline,
    V15dNewestOnlyPipeline,
    V15eActiveNewestPipeline,
)
from decorag.providers.embeddings import BaseEmbedder, SentenceTransformersEmbedder, create_embedder
from decorag.providers.llm import BaseLLM, create_llm
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import EvalScorecard, SourceDocument
from decorag.storage.memory import MemoryVectorStore
from decorag.telemetry import init_telemetry

app = typer.Typer(help="DECO-RAG research & benchmark CLI.")
console = Console()

AVAILABLE_PIPELINES = (
    "v0",
    "v1",
    "v1.5a",
    "v1.5b",
    "newest_only",
    "active_newest",
    "v2",
    "v2_no_po",
    "v2_no_crc",
    "v2_no_qrrf",
)


def _create_shared_backbone(
    neural: bool,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    nli_model: str = "cross-encoder/nli-distilroberta-base",
) -> tuple[object, BaseEmbedder, BaseLLM, object | None, object | None]:
    settings = get_settings()
    init_telemetry(settings)
    llm = create_llm(settings)
    if neural:
        console.print(
            f"[cyan]Loading real neural backbone: embed={embedding_model}, "
            f"rerank={reranker_model}, nli={nli_model}[/cyan]"
        )
        embedder: BaseEmbedder = SentenceTransformersEmbedder(model_name=embedding_model)
        reranker: object | None = NeuralCrossEncoderReranker(model_name=reranker_model)
        nli: object | None = NeuralNLIRebuttalDetector(model_name=nli_model)
    else:
        embedder = create_embedder(settings)
        reranker = None
        nli = None
    return settings, embedder, llm, reranker, nli


def _build_pipeline(
    pipeline_name: str,
    *,
    embedder: BaseEmbedder,
    llm: BaseLLM,
    reranker: object | None = None,
    nli: object | None = None,
    alpha: float = 0.10,
) -> BaseRAGPipeline:
    store = MemoryVectorStore()

    if pipeline_name == "v0":
        return V0NaiveRAGPipeline(embedder=embedder, llm=llm, store=store)
    if pipeline_name == "v1":
        return V1HybridRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            neural_reranker=reranker,
        )
    if pipeline_name == "v1.5a":
        return V15aScalarConflictPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "v1.5b":
        return V15bBinaryConformalPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            alpha=alpha,
            neural_reranker=reranker,
        )
    if pipeline_name == "v1.5c":
        return V15cLLMJudgeConflictPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            neural_reranker=reranker,
        )
    if pipeline_name == "newest_only":
        return V15dNewestOnlyPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            alpha=alpha,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "active_newest":
        return V15eActiveNewestPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            alpha=alpha,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "v2":
        return V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            name="v2_deco_rag",
            alpha=alpha,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "v2_no_po":
        return V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            name="v2_no_po",
            alpha=alpha,
            use_partial_order=False,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "v2_no_crc":
        return V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            name="v2_no_crc",
            alpha=alpha,
            use_crc=False,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    if pipeline_name == "v2_no_qrrf":
        return V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=store,
            name="v2_no_qrrf",
            alpha=alpha,
            use_qrrf=False,
            neural_reranker=reranker,
            neural_nli=nli,
        )
    raise typer.BadParameter(
        f"Unknown pipeline '{pipeline_name}'. Choose from: {', '.join(AVAILABLE_PIPELINES)}"
    )


@app.command("eval")
def eval_cmd(
    pipeline: Annotated[str, typer.Option(help="Pipeline version to evaluate.")] = "v2",
    dataset: Annotated[Path, typer.Option(help="Path to benchmark JSON.")] = Path(
        "data/benchmarks/scope_conflict_v0.json"
    ),
    split: Annotated[str, typer.Option(help="Dataset split: dev | cal | test | all")] = "test",
    top_k: Annotated[int, typer.Option(help="Top-K chunks passed to generator.")] = 5,
    alpha: Annotated[float, typer.Option(help="Target Conformal Risk Control alpha.")] = 0.10,
    neural: Annotated[bool, typer.Option(help="Use real neural BGE + MiniLM + DeBERTa-NLI models.")] = False,
    output: Annotated[Path, typer.Option(help="Output path for JSON scorecard.")] = Path(
        "results/scorecard.json"
    ),
) -> None:
    """Run a reproducible benchmark evaluation and save the JSON scorecard."""
    settings, embedder, llm, reranker, nli = _create_shared_backbone(neural=neural)
    pipe = _build_pipeline(
        pipeline,
        embedder=embedder,
        llm=llm,
        reranker=reranker,
        nli=nli,
        alpha=alpha,
    )
    scorecard = run_benchmark(
        pipeline=pipe,
        dataset_path=dataset,
        split=split,
        top_k=top_k,
        config_snapshot={
            "embedder": embedder.name,
            "llm": llm.name,
            "neural_backbone": neural,
            "top_k": top_k,
            "alpha": alpha,
            "seed": settings.random_seed,
        },
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")

    table = Table(title=f"DECO-RAG Scorecard: {scorecard.pipeline_name} ({scorecard.split})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    for key, val in scorecard.metrics.items():
        fmt = f"{val:.1f}" if "ms" in key or key == "count" else f"{val:.3f}"
        table.add_row(key, fmt)
    console.print(table)

    cat_table = Table(title="Breakdown by Category")
    cat_table.add_column("Category", style="magenta")
    cat_table.add_column("N", justify="right")
    cat_table.add_column("NDCG@10", justify="right")
    cat_table.add_column("Action Acc", justify="right")
    cat_table.add_column("Epistemic Risk ↓", justify="right")
    cat_table.add_column("Fact Hit ↑", justify="right")
    cat_table.add_column("Leak ↓", justify="right")
    for cat, m in scorecard.by_category.items():
        cat_table.add_row(
            cat,
            f"{int(m['count'])}",
            f"{m['ndcg_at_10']:.3f}",
            f"{m['action_accuracy']:.3f}",
            f"{m['epistemic_risk']:.3f}",
            f"{m['required_fact_hit_rate']:.3f}",
            f"{m['forbidden_leak_rate']:.3f}",
        )
    console.print(cat_table)
    console.print(f"[green]Saved scorecard to {output}[/green]")


@app.command("shootout")
def shootout_cmd(
    dataset: Annotated[Path, typer.Option(help="Path to benchmark JSON.")] = Path(
        "data/benchmarks/scope_conflict_v0.json"
    ),
    split: Annotated[str, typer.Option(help="Evaluation split (recommended: test).")] = "test",
    alpha: Annotated[float, typer.Option(help="Target Conformal Risk Control alpha.")] = 0.10,
    neural: Annotated[bool, typer.Option(help="Use real neural BGE + MiniLM + DeBERTa-NLI models.")] = False,
    out_dir: Annotated[Path, typer.Option(help="Directory to store scorecards & tables.")] = Path(
        "results"
    ),
) -> None:
    """Run all baselines + DECO-RAG + ablations with paired bootstrap significance tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    settings, embedder, llm, reranker, nli = _create_shared_backbone(neural=neural)
    scorecards: list[EvalScorecard] = []

    for name in AVAILABLE_PIPELINES:
        pipe = _build_pipeline(
            name,
            embedder=embedder,
            llm=llm,
            reranker=reranker,
            nli=nli,
            alpha=alpha,
        )
        sc = run_benchmark(
            pipeline=pipe,
            dataset_path=dataset,
            split=split,
            top_k=5,
            config_snapshot={
                "embedder": embedder.name,
                "llm": llm.name,
                "neural_backbone": neural,
                "alpha": alpha,
                "seed": settings.random_seed,
            },
        )
        scorecards.append(sc)
        suffix = "neural" if neural else "local"
        out_file = out_dir / f"{sc.pipeline_name}_{split}_{suffix}.json"
        out_file.write_text(sc.model_dump_json(indent=2), encoding="utf-8")

    tag = "NEURAL (BGE + MiniLM + DistilRoBERTa-NLI)" if neural else "LOCAL-FAST"
    table = Table(title=f"Blind Shootout [{tag}] on `{split}` (cal -> test, alpha={alpha})")
    table.add_column("Pipeline", style="bold cyan")
    table.add_column("NDCG@10 ↑", justify="right")
    table.add_column("R@20 ↑", justify="right")
    table.add_column("Action Acc ↑", justify="right")
    table.add_column("Epistemic Risk ↓", justify="right")
    table.add_column("Fact Hit ↑", justify="right")
    table.add_column("Leak Rate ↓", justify="right")
    table.add_column("p50 (ms)", justify="right")

    for sc in scorecards:
        m = sc.metrics
        style = "bold green" if sc.pipeline_name == "v2_deco_rag" else None
        table.add_row(
            sc.pipeline_name,
            f"{m['ndcg_at_10']:.3f}",
            f"{m['recall_at_20']:.3f}",
            f"{m['action_accuracy']:.3f}",
            f"{m['epistemic_risk']:.3f}",
            f"{m['required_fact_hit_rate']:.3f}",
            f"{m['forbidden_leak_rate']:.3f}",
            f"{m['latency_p50_ms']:.1f}",
            style=style,
        )
    console.print(table)

    # Paired Bootstrap Statistical Significance: DECO-RAG vs every competitor baseline
    by_name = {sc.pipeline_name: sc for sc in scorecards}
    deco_sc = by_name["v2_deco_rag"]
    sig_table = Table(title="Paired Bootstrap Significance (v2_deco_rag vs. Baselines, B=2000)")
    sig_table.add_column("Baseline", style="magenta")
    sig_table.add_column("Metric", style="cyan")
    sig_table.add_column("DECO", justify="right")
    sig_table.add_column("Base", justify="right")
    sig_table.add_column("Delta [95% CI]", justify="right")
    sig_table.add_column("p-value", justify="right")

    sig_records: list[dict[str, object]] = []
    for base_name in ("v0_naive", "v1_hybrid", "v1_5a_scalar_conflict", "v1_5b_binary_conformal", "v2_no_po"):
        base_sc = by_name[base_name]
        for metric_name, higher in (
            ("action_accuracy", True),
            ("epistemic_risk", False),
            ("forbidden_leak_rate", False),
        ):
            res = paired_bootstrap_test(deco_sc, base_sc, metric_name, higher_is_better=higher)
            sig_records.append(dict(res.__dict__))
            p_str = f"[green]{res.p_value:.4f}*[/green]" if res.significant_at_05 else f"{res.p_value:.4f}"
            sig_table.add_row(
                base_name,
                metric_name,
                f"{res.deco_mean:.3f}",
                f"{res.baseline_mean:.3f}",
                f"{res.delta:+.3f} [{res.ci_low:+.3f}, {res.ci_high:+.3f}]",
                p_str,
            )
    console.print(sig_table)

    suffix = "neural" if neural else "local"
    md_path = out_dir / f"ablation_{split}_{suffix}.md"
    tex_path = out_dir / f"ablation_{split}_{suffix}.tex"
    sig_path = out_dir / f"significance_{split}_{suffix}.json"
    md_path.write_text(format_ablation_markdown(scorecards), encoding="utf-8")
    tex_path.write_text(format_ablation_latex(scorecards), encoding="utf-8")
    sig_path.write_text(json.dumps(sig_records, indent=2), encoding="utf-8")
    console.print(f"[green]Saved Markdown -> {md_path} | LaTeX -> {tex_path} | Stats -> {sig_path}[/green]")


@app.command("pareto")
def pareto_cmd(
    dataset: Annotated[Path, typer.Option(help="Path to benchmark JSON.")] = Path(
        "data/benchmarks/scope_conflict_v0.json"
    ),
    split: Annotated[str, typer.Option(help="Evaluation split (test).")] = "test",
    neural: Annotated[bool, typer.Option(help="Use real neural BGE + MiniLM + DeBERTa-NLI models.")] = False,
) -> None:
    """Sweep Conformal Risk Control target alpha to verify empirical risk <= alpha."""
    _, embedder, llm, reranker, nli = _create_shared_backbone(neural=neural)
    alphas = [0.05, 0.10, 0.15, 0.20, 0.30]
    table = Table(title=f"DECO-RAG 4-CRC Risk-Utility Pareto Curve (`cal` -> `{split}`)")
    table.add_column("Target alpha", justify="right", style="cyan")
    table.add_column("lambda_cov", justify="right")
    table.add_column("lambda_conf", justify="right")
    table.add_column("Test Epistemic Risk ↓", justify="right")
    table.add_column("Selective Utility ↑", justify="right")
    table.add_column("Action Acc ↑", justify="right")
    table.add_column("Bound Holds?", justify="center")

    for a in alphas:
        pipe = _build_pipeline("v2", embedder=embedder, llm=llm, reranker=reranker, nli=nli, alpha=a)
        sc = run_benchmark(pipeline=pipe, dataset_path=dataset, split=split, top_k=5)
        assert isinstance(pipe, V2DecoRAGPipeline)
        p = pipe.crc_params
        risk = sc.metrics["epistemic_risk"]
        holds = "[green]YES[/green]" if risk <= a + 1e-9 else "[yellow]FINITE-N VAR[/yellow]"
        table.add_row(
            f"{a:.2f}",
            f"{p.lambda_cov:.3f}" if p else "-",
            f"{p.lambda_conf:.3f}" if p else "-",
            f"{risk:.3f}",
            f"{sc.metrics['selective_utility']:.3f}",
            f"{sc.metrics['action_accuracy']:.3f}",
            holds,
        )
    console.print(table)


@app.command("beir")
def beir_cmd(
    dataset: Annotated[str, typer.Option(help="BEIR dataset: scifact | nfcorpus")] = "nfcorpus",
    rerank_pool: Annotated[int, typer.Option(help="Candidates passed to neural cross-encoder.")] = 50,
    max_queries: Annotated[int | None, typer.Option(help="Optional cap on test queries.")] = None,
    output: Annotated[Path, typer.Option(help="Output JSON path.")] = Path("results/beir_nfcorpus.json"),
) -> None:
    """Run public BEIR benchmark (`scifact` or `nfcorpus`) with Q-RRF + Rank-Fused Rerank."""
    res = run_beir_benchmark(dataset_name=dataset, rerank_pool=rerank_pool, max_queries=max_queries)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(res, indent=2), encoding="utf-8")

    table = Table(title=f"Public {res['benchmark']} ({res['num_docs']} docs, {res['num_queries']} test queries, pool={rerank_pool})")
    table.add_column("Method", style="bold cyan")
    table.add_column("NDCG@10 ↑", justify="right")
    table.add_column("Recall@10 ↑", justify="right")
    table.add_column("Recall@20 ↑", justify="right")
    table.add_column("MRR ↑", justify="right")
    table.add_column("Top-20 Fail ↓", justify="right")
    table.add_column("Fail Drop % ↑", justify="right")
    table.add_column("p50 (ms)", justify="right")

    for method, m in res["summary"].items():
        style = "bold green" if method == "deco_qrrf_rerank" else None
        table.add_row(
            method,
            f"{m['ndcg_at_10']:.4f}",
            f"{m['recall_at_10']:.4f}",
            f"{m['recall_at_20']:.4f}",
            f"{m['mrr']:.4f}",
            f"{m['top20_failure_rate']:.4f}",
            f"{m['top20_failure_drop_pct']:+.1f}%",
            f"{m['latency_p50_ms']:.1f}",
            style=style,
        )
    console.print(table)
    for base, stats in res["significance_vs_deco_qrrf_rerank"].items():
        console.print(f"  vs {base}: delta NDCG@10 = {stats['delta_ndcg10']:+.4f} (p = {stats['p_value']:.4f})")
    console.print(f"[green]Saved {res['benchmark']} results to {output}[/green]")


@app.command("beir-scifact")
def beir_scifact_cmd(
    rerank_pool: Annotated[int, typer.Option(help="Candidates passed to neural cross-encoder.")] = 50,
    max_queries: Annotated[int | None, typer.Option(help="Optional cap on test queries (None = all 300).")] = None,
    output: Annotated[Path, typer.Option(help="Output JSON path.")] = Path("results/beir_scifact.json"),
) -> None:
    """Run public BEIR SciFact (5,183 abstracts, 300 test queries) retrieval benchmark."""
    res = run_beir_scifact_benchmark(rerank_pool=rerank_pool, max_queries=max_queries)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(res, indent=2), encoding="utf-8")

    table = Table(title=f"Public BEIR SciFact ({res['num_docs']} docs, {res['num_queries']} test queries)")
    table.add_column("Method", style="bold cyan")
    table.add_column("NDCG@10 ↑", justify="right")
    table.add_column("Recall@10 ↑", justify="right")
    table.add_column("Recall@20 ↑", justify="right")
    table.add_column("MRR ↑", justify="right")
    table.add_column("Top-20 Fail ↓", justify="right")
    table.add_column("Fail Drop % ↑", justify="right")
    table.add_column("p50 (ms)", justify="right")

    for method, m in res["summary"].items():
        style = "bold green" if method == "deco_qrrf_rerank" else None
        table.add_row(
            method,
            f"{m['ndcg_at_10']:.4f}",
            f"{m['recall_at_10']:.4f}",
            f"{m['recall_at_20']:.4f}",
            f"{m['mrr']:.4f}",
            f"{m['top20_failure_rate']:.4f}",
            f"{m['top20_failure_drop_pct']:+.1f}%",
            f"{m['latency_p50_ms']:.1f}",
            style=style,
        )
    console.print(table)

    console.print("[bold]Paired Bootstrap Significance (deco_qrrf_rerank vs. baselines):[/bold]")
    for base, stats in res["significance_vs_deco_qrrf_rerank"].items():
        console.print(
            f"  vs {base}: delta NDCG@10 = {stats['delta_ndcg10']:+.4f} (p = {stats['p_value']:.4f})"
        )
    console.print(f"[green]Saved BEIR SciFact results to {output}[/green]")


@app.command("compare")
def compare_cmd(
    scorecards: Annotated[list[Path], typer.Argument(help="Paths to scorecard JSON files.")],
    latex_out: Annotated[Path | None, typer.Option(help="Optional path to save LaTeX table.")] = None,
) -> None:
    """Compare multiple pipeline scorecards as Markdown and optional LaTeX table."""
    loaded = [
        EvalScorecard.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in scorecards
    ]
    md = format_ablation_markdown(loaded)
    console.print(md)
    if latex_out is not None:
        tex = format_ablation_latex(loaded)
        latex_out.parent.mkdir(parents=True, exist_ok=True)
        latex_out.write_text(tex, encoding="utf-8")
        console.print(f"[green]Saved LaTeX table to {latex_out}[/green]")


@app.command("extract-metadata")
def extract_metadata_cmd(
    input_dir: Annotated[Path, typer.Argument(help="Directory of raw .md/.txt files.")],
    output: Annotated[Path, typer.Option(help="Output structured corpus JSON path.")] = Path(
        "results/extracted_corpus.json"
    ),
    mode: Annotated[str, typer.Option(help="Extraction mode: fast | llm")] = "fast",
) -> None:
    """Automatically extract (status, authority, effective_date, scope) from raw documents."""
    settings = get_settings()
    llm = create_llm(settings) if mode == "llm" else None
    docs, log = load_raw_directory(input_dir, mode=mode, llm=llm)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps([d.model_dump(mode="json") for d in docs], indent=2), encoding="utf-8")
    console.print(f"[green]Extracted metadata for {len(docs)} documents -> {output}[/green]")
    for item in log[:10]:
        console.print(
            f"  [cyan]{item['doc_id']}[/cyan] | status={item['status']} | auth={item['authority']} "
            f"| date={item['effective_date']} | scope={item['scope']} | conf={item['confidence']:.2f}"
        )


_BENCHMARK_SOURCE_MARKERS = (
    "scope_conflict",
    "enterprise_docs",
    "audit_shop_40",
    "audit_whole_shops_5",
    "real_world_peps",
    "realconflict",
)


def _is_benchmark_source(source: str) -> bool:
    low = source.lower()
    return any(marker in low for marker in _BENCHMARK_SOURCE_MARKERS)


def _has_local_ml() -> bool:
    import importlib.util

    try:
        return (
            importlib.util.find_spec("sentence_transformers") is not None
            and importlib.util.find_spec("torch") is not None
        )
    except (ImportError, ValueError):
        return False


@app.command("audit")
def audit_cmd(
    source: Annotated[
        str,
        typer.Argument(help="Folder of .md/.txt docs, JSON corpus file, OR website URL (http:// or https://)."),
    ],
    out_dir: Annotated[Path, typer.Option(help="Directory to write audit reports.")] = Path(
        "results/audit_report"
    ),
    name: Annotated[str | None, typer.Option(help="Report title / shop or corpus name.")] = None,
    llm_mode: Annotated[
        bool,
        typer.Option("--llm", help="Use two-pass LLM contradiction mode (reads model & API key from .env; no SPODEG/shop_rules)."),
    ] = False,
    max_input_chars: Annotated[
        int,
        typer.Option(help="Maximum total characters sent to the LLM in --llm mode before stopping with an error."),
    ] = DEFAULT_MAX_INPUT_CHARS,
    neural: Annotated[
        bool | None,
        typer.Option("--neural/--no-neural", help="Use neural BGE + NLI models (auto-detected if omitted)."),
    ] = None,
    embed_model: Annotated[
        str | None,
        typer.Option(help="Optional HuggingFace embedding model override (e.g., BAAI/bge-large-en-v1.5)."),
    ] = None,
    nli_model: Annotated[
        str | None,
        typer.Option(help="Optional HuggingFace NLI model override (e.g., MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli)."),
    ] = None,
    nli_aggregation: Annotated[
        str,
        typer.Option(help="Bidirectional NLI aggregation: min | geom | mean."),
    ] = "min",
    llm_verify: Annotated[bool, typer.Option(help="Verify clashes using configured LLM.")] = False,
    verify_all_llm: Annotated[
        bool,
        typer.Option(help="When --llm-verify is enabled, verify ALL flagged pairs >=0.35 (not only 0.30-0.85)."),
    ] = False,
    extract_mode: Annotated[str, typer.Option(help="Metadata extraction mode: fast | llm")] = "fast",
    max_pages: Annotated[int, typer.Option(help="Maximum pages to crawl when source is a website URL.")] = 20,
    max_chars: Annotated[
        int | None,
        typer.Option(help="Optional maximum characters per document to audit (default: full document)."),
    ] = None,
    top_k_neighbors: Annotated[int, typer.Option(help="Top-K nearest cross-doc neighbors per chunk.")] = 8,
    min_cosine: Annotated[
        float | None,
        typer.Option(help="Minimum cosine similarity for candidate pairs (default: 0.74 neural, 0.25 lightweight)."),
    ] = None,
    rebuttal_threshold: Annotated[
        float | None,
        typer.Option(help="Minimum rebuttal confidence for findings (default: 0.55)."),
    ] = None,
    keep_faq_qa: Annotated[
        bool | None,
        typer.Option(
            "--keep-faq-qa/--no-keep-faq-qa",
            help="Keep each FAQ question in the same chunk as its answer (default: on for website pages, off otherwise).",
        ),
    ] = None,
) -> None:
    """Run offline DECO-RAG conflict, stale-policy, and scope-split audit on a folder, JSON file, or website URL."""
    if llm_mode:
        try:
            llm_cfg = load_llm_audit_config()
        except LLMAuditError as exc:
            console.print(f"[bold red]LLM audit configuration error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

        report_name = name
        if is_website_url(source):
            console.print(f"[cyan]Reading website pages from {source} (up to {max_pages} pages)...[/cyan]")
            try:
                docs, _ = load_website_url(source, max_pages=max_pages, extract_metadata=False)
            except Exception as exc:
                console.print(f"[bold red]Failed to read website {source}:[/bold red] {exc}")
                raise typer.Exit(code=1) from exc
            if report_name is None:
                report_name = source
        else:
            source_path = Path(source)
            if not source_path.exists():
                console.print(f"[bold red]Source not found:[/bold red] {source}")
                raise typer.Exit(code=1)
            if source_path.is_dir():
                docs = load_raw_pages_for_llm(source_path)
            else:
                raw = json.loads(source_path.read_text(encoding="utf-8"))
                docs = [SourceDocument.model_validate(item) for item in raw]
            if report_name is None:
                report_name = source_path.name or "Knowledge Base"

        if max_chars is not None and max_chars > 0:
            docs = [d.model_copy(update={"content": d.content[:max_chars]}) for d in docs]

        console.print(f"[cyan]Running two-pass LLM audit with model `{llm_cfg.model}` ({len(docs)} pages)...[/cyan]")
        try:
            report = audit_corpus_llm(
                documents=docs,
                corpus_name=report_name,
                config=llm_cfg,
                max_input_chars=max_input_chars,
            )
        except LLMAuditError as exc:
            console.print(f"[bold red]LLM audit failed:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

        out_dir.mkdir(parents=True, exist_ok=True)
        summary_md = render_audit_summary(report)
        (out_dir / "audit_summary.md").write_text(summary_md, encoding="utf-8")
        (out_dir / "audit_client.html").write_text(render_audit_client_html(report), encoding="utf-8")
        (out_dir / "audit_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        (out_dir / "audit_report.md").write_text(render_audit_markdown(report), encoding="utf-8")
        (out_dir / "audit_report.html").write_text(render_audit_html(report), encoding="utf-8")

        console.print()
        console.print(summary_md, markup=False)
        console.print(
            f"Saved reports -> [cyan]{out_dir / 'audit_summary.md'}[/cyan], "
            f"[cyan]{out_dir / 'audit_client.html'}[/cyan], audit_report.html, .md, .json"
        )
        return

    ml_installed = _has_local_ml()
    if neural is True or embed_model or nli_model:
        if not ml_installed:
            console.print(
                "[bold red]Neural mode requires optional local ML packages that are not installed.[/bold red]\n"
                "Install them with:\n"
                '  [cyan]pip install "deco-rag\\[local-ml]"[/cyan]   (or [cyan]uv sync --extra local-ml[/cyan])\n'
                "Or run immediately without neural models:\n"
                f"  [cyan]decorag audit {source} --no-neural[/cyan]"
            )
            raise typer.Exit(code=2)
        use_neural = True
    elif neural is False:
        use_neural = False
    else:
        use_neural = ml_installed
        if not use_neural:
            console.print(
                "[yellow]Note: Running in lightweight mode (optional neural models not installed). "
                'For higher accuracy, install: pip install "deco-rag\\[local-ml]"[/yellow]'
            )

    effective_min_cosine = min_cosine if min_cosine is not None else (0.74 if use_neural else 0.25)
    effective_rebuttal_threshold = rebuttal_threshold if rebuttal_threshold is not None else 0.55
    is_web = is_website_url(source)
    effective_keep_faq_qa = keep_faq_qa if keep_faq_qa is not None else is_web

    limit_warning: str | None = None
    if (min_cosine is None or rebuttal_threshold is None) and not _is_benchmark_source(source):
        limit_warning = (
            "These limits were tuned on our test data, not on your documents. "
            "Results may be less accurate."
        )
        console.print(f"[yellow]Warning: {limit_warning}[/yellow]")

    settings = get_settings()
    init_telemetry(settings)
    llm: BaseLLM | None = create_llm(settings) if (llm_verify or extract_mode == "llm") else None
    if use_neural:
        emb_name = embed_model or "BAAI/bge-small-en-v1.5"
        nli_name = nli_model or "cross-encoder/nli-distilroberta-base"
        console.print(f"[cyan]Loading real neural backbone: embed={emb_name}, nli={nli_name}[/cyan]")
        embedder: BaseEmbedder = SentenceTransformersEmbedder(model_name=emb_name)
        nli: object | None = NeuralNLIRebuttalDetector(model_name=nli_name, aggregation=nli_aggregation)
    else:
        embedder = create_embedder(settings)
        nli = None

    meta_warnings: list[dict[str, object]] = []
    if limit_warning is not None:
        meta_warnings.append(
            {
                "scope": "limits",
                "warning": limit_warning,
                "min_cosine": effective_min_cosine,
                "rebuttal_threshold": effective_rebuttal_threshold,
            }
        )
    explicit_date_doc_ids: set[str] | None = None
    report_name = name
    if is_web:
        console.print(f"[cyan]Reading website pages from {source} (up to {max_pages} pages)...[/cyan]")
        try:
            docs, log = load_website_url(
                source,
                max_pages=max_pages,
                mode=extract_mode,
                llm=llm if extract_mode == "llm" else None,
            )
        except Exception as exc:
            console.print(f"[bold red]Failed to read website {source}:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
        meta_warnings.extend(
            {"doc_id": x["doc_id"], "warnings": x["warnings"]}
            for x in log
            if x["warnings"]
        )
        explicit_date_doc_ids = {str(x["doc_id"]) for x in log if x.get("has_real_date")}
        if report_name is None:
            report_name = source
    else:
        source_path = Path(source)
        if not source_path.exists():
            console.print(f"[bold red]Source not found:[/bold red] {source}")
            raise typer.Exit(code=1)
        if source_path.is_dir():
            docs, log, explicit_date_doc_ids = load_audit_directory(
                source_path, mode=extract_mode, llm=llm if extract_mode == "llm" else None
            )
            meta_warnings.extend(
                {"doc_id": x["doc_id"], "warnings": x["warnings"]}
                for x in log
                if x["warnings"]
            )
        else:
            raw = json.loads(source_path.read_text(encoding="utf-8"))
            docs = [SourceDocument.model_validate(item) for item in raw]
        if report_name is None:
            report_name = source_path.name or "Knowledge Base"

    if max_chars is not None and max_chars > 0:
        docs = [d.model_copy(update={"content": d.content[:max_chars]}) for d in docs]

    report = audit_corpus(
        documents=docs,
        embedder=embedder,
        corpus_name=report_name,
        neural_nli=nli,
        llm_verifier=llm if llm_verify else None,
        top_k_neighbors=top_k_neighbors,
        min_cosine=effective_min_cosine,
        rebuttal_threshold=effective_rebuttal_threshold,
        nli_aggregation=nli_aggregation,
        verify_all_flagged_with_llm=verify_all_llm,
        metadata_warnings=meta_warnings,
        shop_rules=True,
        explicit_date_doc_ids=explicit_date_doc_ids,
        keep_faq_qa_together=effective_keep_faq_qa,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_md = render_audit_summary(report)
    (out_dir / "audit_summary.md").write_text(summary_md, encoding="utf-8")
    (out_dir / "audit_client.html").write_text(render_audit_client_html(report), encoding="utf-8")
    (out_dir / "audit_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "audit_report.md").write_text(render_audit_markdown(report), encoding="utf-8")
    (out_dir / "audit_report.html").write_text(render_audit_html(report), encoding="utf-8")

    console.print()
    console.print(summary_md, markup=False)
    console.print(
        f"Saved reports -> [cyan]{out_dir / 'audit_summary.md'}[/cyan], "
        f"[cyan]{out_dir / 'audit_client.html'}[/cyan], audit_report.html, .md, .json"
    )


def _parse_remove_indices(raw: str | None) -> list[int]:
    if not raw or not raw.strip():
        return []
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            num = int(tok)
        except ValueError as exc:
            raise typer.BadParameter(f"Invalid finding number '{tok}' in --remove (expected integers like 3,10).") from exc
        out.append(num)
    return out


def _parse_reason_overrides(raw_items: list[str] | None) -> dict[int, str]:
    out: dict[int, str] = {}
    for item in raw_items or []:
        sep = "=" if "=" in item else (":" if ":" in item else "")
        if not sep:
            raise typer.BadParameter(
                f"Invalid --set-reason value '{item}'. Use the form 'N=New reason text' (e.g. '2=Returns are 30 days, not 60')."
            )
        num_str, text = item.split(sep, 1)
        try:
            num = int(num_str.strip())
        except ValueError as exc:
            raise typer.BadParameter(
                f"Invalid finding number '{num_str.strip()}' in --set-reason (expected 'N=New reason text')."
            ) from exc
        if not text.strip():
            raise typer.BadParameter(f"Replacement reason for finding {num} cannot be empty.")
        out[num] = text.strip()
    return out


@app.command("report")
def report_cmd(
    report_json: Annotated[Path, typer.Argument(help="Path to an existing audit_report.json file.")],
    remove: Annotated[
        str | None,
        typer.Option("--remove", help="Comma-separated 1-based finding numbers to remove (e.g. 3,10)."),
    ] = None,
    set_reason: Annotated[
        list[str] | None,
        typer.Option(
            "--set-reason",
            help="Replace a finding's reason as 'N=New reason text' (repeatable, e.g. --set-reason '2=Customer pays return postage').",
        ),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="Output directory for rebuilt reports (defaults to report_json's folder)."),
    ] = None,
) -> None:
    """Rebuild audit reports from an existing audit_report.json without calling any LLM."""
    if not report_json.exists():
        console.print(f"[bold red]Report JSON not found:[/bold red] {report_json}")
        raise typer.Exit(code=1)

    remove_nums = _parse_remove_indices(remove)
    reason_overrides = _parse_reason_overrides(set_reason)

    try:
        loaded = load_audit_report(report_json)
        updated = edit_audit_report(
            loaded,
            remove_numbers=remove_nums,
            replace_reasons=reason_overrides,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        console.print(f"[bold red]Could not rebuild report:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    target_dir = out_dir or report_json.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    summary_md = render_audit_summary(updated)
    (target_dir / "audit_report.json").write_text(json.dumps(updated.to_dict(), indent=2), encoding="utf-8")
    (target_dir / "audit_summary.md").write_text(summary_md, encoding="utf-8")
    (target_dir / "audit_client.html").write_text(render_audit_client_html(updated), encoding="utf-8")
    (target_dir / "audit_report.md").write_text(render_audit_markdown(updated), encoding="utf-8")
    (target_dir / "audit_report.html").write_text(render_audit_html(updated), encoding="utf-8")

    console.print()
    console.print(summary_md, markup=False)
    console.print(
        f"Rebuilt reports -> [cyan]{target_dir / 'audit_summary.md'}[/cyan], "
        f"[cyan]{target_dir / 'audit_client.html'}[/cyan], audit_report.html, .md, .json"
    )


if __name__ == "__main__":
    app()
