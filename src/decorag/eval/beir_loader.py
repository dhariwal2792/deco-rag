"""BEIR dataset loader (SciFact, NFCorpus, FiQA) for zero-shot retrieval benchmarking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from decorag.schemas import AuthorityTier, DocumentStatus, SourceDocument


@dataclass
class BEIRSubset:
    name: str
    documents: list[SourceDocument]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def load_beir_from_dir(beir_dir: Path, split: str = "test") -> BEIRSubset:
    """Load a standard BEIR directory containing corpus.jsonl, queries.jsonl, and qrels/<split>.tsv."""
    corpus_file = beir_dir / "corpus.jsonl"
    queries_file = beir_dir / "queries.jsonl"
    qrels_file = beir_dir / "qrels" / f"{split}.tsv"

    if not (corpus_file.exists() and queries_file.exists() and qrels_file.exists()):
        raise FileNotFoundError(
            f"Expected BEIR files in {beir_dir}: corpus.jsonl, queries.jsonl, qrels/{split}.tsv"
        )

    documents: list[SourceDocument] = []
    with corpus_file.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = row.get("title", "")
            text = row.get("text", "")
            full_text = f"{title}\n\n{text}".strip() if title else text
            documents.append(
                SourceDocument(
                    doc_id=str(row["_id"]),
                    title=title or str(row["_id"]),
                    content=full_text,
                    authority=AuthorityTier.OFFICIAL_POLICY,
                    status=DocumentStatus.ACTIVE,
                )
            )

    queries: dict[str, str] = {}
    with queries_file.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row["text"])

    qrels: dict[str, dict[str, int]] = {}
    with qrels_file.open("r", encoding="utf-8") as f:
        header = f.readline()
        _ = header
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, doc_id, score = parts[0], parts[1], int(parts[2])
            if score > 0:
                qrels.setdefault(qid, {})[doc_id] = score

    # Keep only queries that appear in qrels
    filtered_queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return BEIRSubset(
        name=beir_dir.name,
        documents=documents,
        queries=filtered_queries,
        qrels=qrels,
    )
