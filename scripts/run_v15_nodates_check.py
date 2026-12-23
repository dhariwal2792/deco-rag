"""Verify true 100% Dropped Metadata (including effective_date!) with Blind vs. Self-Defending SPODEG."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from decorag.eval.metrics import (
    check_forbidden_leak,
    check_required_substrings,
    crc_controlled_risk_loss,
    epistemic_risk_loss,
)
from decorag.eval.runner import load_benchmark_bundle
from decorag.pipelines import V2DecoRAGPipeline
from decorag.providers.embeddings import SentenceTransformersEmbedder
from decorag.providers.llm import LocalExtractiveLLM
from decorag.providers.neural import NeuralCrossEncoderReranker, NeuralNLIRebuttalDetector
from decorag.schemas import (
    AuthorityTier,
    DocumentStatus,
    EvidenceScope,
    QueryRequest,
    SourceDocument,
)
from decorag.storage.memory import MemoryVectorStore


def main() -> None:
    _, base_docs, queries = load_benchmark_bundle(Path("data/benchmarks/scope_conflict_200.json"))
    cal_q = [q for q in queries if q.split == "cal"]
    test_q = [q for q in queries if q.split == "test"]
    embedder = SentenceTransformersEmbedder("BAAI/bge-small-en-v1.5")
    reranker = NeuralCrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    nli = NeuralNLIRebuttalDetector("cross-encoder/nli-distilroberta-base")
    llm = LocalExtractiveLLM()

    # Strip ALL metadata including effective_date!
    stripped_docs: list[SourceDocument] = []
    for d in base_docs:
        nd = copy.deepcopy(d)
        nd.status = DocumentStatus.ACTIVE
        nd.authority = AuthorityTier.OFFICIAL_POLICY
        nd.scope = EvidenceScope()
        nd.effective_date = date(2026, 1, 1)
        stripped_docs.append(nd)

    out: dict[str, Any] = {"matcher_version": "v1.5.2_tightened"}
    for label, verify_meta in (("100pct_dropped_no_dates_blind", False), ("100pct_dropped_no_dates_self_defending", True)):
        pipe = V2DecoRAGPipeline(
            embedder=embedder,
            llm=llm,
            store=MemoryVectorStore(),
            alpha=0.05,
            neural_reranker=reranker,
            neural_nli=nli,
            verify_metadata_consistency=verify_meta,
        )
        pipe.index_documents(stripped_docs)
        pipe.calibrate(cal_q)
        accs, l_crcs, l_fulls, fhs, leaks, sup_hits, sup_leaks = [], [], [], [], [], [], []
        sup_actions: dict[str, int] = {}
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
                sup_actions[resp.action.value] = sup_actions.get(resp.action.value, 0) + 1
        res = {
            "action_accuracy": float(np.mean(accs)),
            "l_crc": float(np.mean(l_crcs)),
            "l_full": float(np.mean(l_fulls)),
            "fact_hit": float(np.mean(fhs)),
            "overall_leak": float(np.mean(leaks)),
            "supersession_fact_hit": float(np.mean(sup_hits)),
            "supersession_stale_leak": float(np.mean(sup_leaks)),
            "supersession_actions": sup_actions,
        }
        out[label] = res
        print(
            f"  {label:40s} | Acc={res['action_accuracy']:.3f} L_CRC={res['l_crc']:.3f} "
            f"Fact={res['fact_hit']:.3f} SupFact={res['supersession_fact_hit']:.3f} "
            f"SupLeak={res['supersession_stale_leak']:.3f} actions={sup_actions}"
        )

    out_path = Path("results/v15_nodates_check.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
