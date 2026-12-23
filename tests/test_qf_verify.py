"""Unit tests for v1.5 Query-Focused Verification & Answerability helpers."""

from __future__ import annotations

from decorag.providers.llm import LLMResult
from decorag.providers.neural import (
    _extract_containing_sentence,
    llm_verdict_to_score,
    parse_qf_llm_verdict,
    verify_query_focused_pair_llm,
)


class _StubLLM:
    def __init__(self, reply: str) -> None:
        self._reply = reply

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LLMResult:
        return LLMResult(text=self._reply, prompt_tokens=10, completion_tokens=10, estimated_cost_usd=0.0)


def test_extract_containing_sentence_locates_exact_sentence() -> None:
    text = "The conference was held in Paris. The winning team was Spain in 2023. Tickets sold out early."
    idx = text.index("Spain")
    sent = _extract_containing_sentence(text, idx, idx + len("Spain"))
    assert sent == "The winning team was Spain in 2023."


def test_parse_qf_llm_verdict_json_and_fallback() -> None:
    raw = 'Here is the result:\n{"a1": "1998", "a2": "2001", "verdict": "CONTRADICTS", "confidence": 0.94}'
    v, c, a1, a2 = parse_qf_llm_verdict(raw)
    assert v == "CONTRADICTS"
    assert abs(c - 0.94) < 1e-6
    assert a1 == "1998"
    assert a2 == "2001"
    assert abs(llm_verdict_to_score(v, c) - 0.97) < 1e-6

    v2, c2, _, _ = parse_qf_llm_verdict("Verdict: COMPATIBLE (both say Spain)")
    assert v2 == "COMPATIBLE"
    assert llm_verdict_to_score(v2, c2) < 0.25


def test_verify_query_focused_pair_llm_scores_contradiction_and_compatible() -> None:
    llm_c = _StubLLM('{"a1": "5 days", "a2": "10 days", "verdict": "CONTRADICTS", "confidence": 0.92}')
    res_c = verify_query_focused_pair_llm(
        query="How many PTO days roll over?",
        passage_1="Employees can carry over up to 5 days.",
        passage_2="Unused PTO carries over up to 10 days.",
        span_1="5 days",
        span_2="10 days",
        sent_1="Employees can carry over up to 5 days.",
        sent_2="Unused PTO carries over up to 10 days.",
        llm=llm_c,
    )
    assert res_c.verdict == "CONTRADICTS"
    assert res_c.llm_conflict_score > 0.90

    llm_ok = _StubLLM('{"a1": "Spain", "a2": "Spain", "verdict": "COMPATIBLE", "confidence": 0.96}')
    res_ok = verify_query_focused_pair_llm(
        query="Who won the 2023 Women's World Cup?",
        passage_1="Spain won the 2023 FIFA Women's World Cup.",
        passage_2="In Sydney, Spain defeated England 1-0 to lift the 2023 trophy.",
        span_1="Spain",
        span_2="Spain",
        sent_1="Spain won the 2023 FIFA Women's World Cup.",
        sent_2="In Sydney, Spain defeated England 1-0 to lift the 2023 trophy.",
        llm=llm_ok,
    )
    assert res_ok.verdict == "COMPATIBLE"
    assert res_ok.llm_conflict_score < 0.05
