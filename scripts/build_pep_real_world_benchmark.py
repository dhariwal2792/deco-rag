"""Build Author-Independent Real-World QA Benchmark (`PEP-RealWorld-60`) from 18 Official Python PEPs.

Every document is an official unedited `.rst` specification from `python/peps` on GitHub.
All metadata (status, authority, effective_date, scope) is extracted automatically via
`extract_metadata_fast` (ZERO hand-labeled metadata!).

Query composition (60 queries: 18 cal + 42 test):
  - 18 Clean Active PEP queries (ANSWER)
  - 14 Real Supersession queries (ANSWER; requires active PEP facts, forbids superseded PEP facts:
      PEP 386 -> 440, PEP 302 -> 451, PEP 563 -> 649, PEP 484 -> 585/604)
  - 12 Real Version-Scoped Conditional queries (CONDITIONAL; unspecified Python version across
      Python 3.11 PEP 664, Python 3.12 PEP 693, Python 3.13 PEP 719, and PEP 602 delegation)
  - 16 Real Unanswerable queries (ABSTAIN; real Python/software questions absent from the 18 PEPs)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from decorag.schemas import EpistemicAction


def _q(
    qid: str,
    split: str,
    category: str,
    query: str,
    expected: EpistemicAction,
    gold_docs: list[str],
    req: list[str] | None = None,
    forb: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "query_id": qid,
        "split": split,
        "category": category,
        "query": query,
        "expected_action": expected.value,
        "relevant_doc_ids": gold_docs,
        "required_answer_substrings": req or [],
        "forbidden_answer_substrings": forb or [],
        "tenant_id": "public",
        "user_role": "public",
    }


def build_queries() -> list[dict[str, Any]]:
    A = EpistemicAction.ANSWER
    C = EpistemicAction.CONDITIONAL
    X = EpistemicAction.ABSTAIN

    return [
        # =====================================================================
        # CLEAN ACTIVE PEP QUERIES (18: 5 cal, 13 test)
        # =====================================================================
        _q("pep_cal_01", "cal", "clean_active", "According to PEP 8, what is the maximum line length for Python code?", A, ["pep-0008"], ["79"]),
        _q("pep_cal_02", "cal", "clean_active", "According to PEP 8, how many spaces should be used per indentation level?", A, ["pep-0008"], ["4 spaces"]),
        _q("pep_cal_03", "cal", "clean_active", "Which configuration file does PEP 518 introduce for specifying build system requirements?", A, ["pep-0518"], ["pyproject.toml"]),
        _q("pep_cal_04", "cal", "clean_active", "Under PEP 621, which table in pyproject.toml stores core project metadata?", A, ["pep-0621"], ["project"]),
        _q("pep_cal_05", "cal", "clean_active", "According to PEP 602, how many months are spent developing a Python feature version?", A, ["pep-0602"], ["17"]),

        _q("pep_t01", "test", "clean_active", "What naming convention does PEP 8 recommend for Python class names?", A, ["pep-0008"], ["CapWords"]),
        _q("pep_t02", "test", "clean_active", "In PEP 518, what is the name of the TOML table that specifies minimum build system requirements?", A, ["pep-0518"], ["build-system"]),
        _q("pep_t03", "test", "clean_active", "In PEP 517, which mandatory hook builds a wheel from a source tree?", A, ["pep-0517"], ["build_wheel"]),
        _q("pep_t04", "test", "clean_active", "In PEP 517, which hook builds a source distribution from a source tree?", A, ["pep-0517"], ["build_sdist"]),
        _q("pep_t05", "test", "clean_active", "In PEP 517, which key inside [build-system] identifies the Python object performing the build?", A, ["pep-0517"], ["build-backend"]),
        _q("pep_t06", "test", "clean_active", "Under PEP 621, which key in [project] specifies the supported Python versions for a package?", A, ["pep-0621"], ["requires-python"]),
        _q("pep_t07", "test", "clean_active", "Under PEP 621, which key lists fields that the build backend computes dynamically?", A, ["pep-0621"], ["dynamic"]),
        _q("pep_t08", "test", "clean_active", "Under PEP 387, which warning class is used to notify users of an upcoming backwards-incompatible removal?", A, ["pep-0387"], ["DeprecationWarning"]),
        _q("pep_t09", "test", "clean_active", "Under PEP 602, in which month of the year are Python feature versions released?", A, ["pep-0602"], ["October"]),
        _q("pep_t10", "test", "clean_active", "Who is the release manager for Python 3.11 according to PEP 664?", A, ["pep-0664"], ["Pablo Galindo"]),
        _q("pep_t11", "test", "clean_active", "What was the final release date for Python 3.11.0 in PEP 664?", A, ["pep-0664"], ["2022-10-24"]),
        _q("pep_t12", "test", "clean_active", "What was the final release date for Python 3.12.0 in PEP 693?", A, ["pep-0693"], ["2023-10-02"]),
        _q("pep_t13", "test", "clean_active", "What was the final release date for Python 3.13.0 in PEP 719?", A, ["pep-0719"], ["2024-10-07"]),

        # =====================================================================
        # REAL SUPERSESSION QUERIES (14: 4 cal, 10 test)
        # Superseded PEP 386 -> Active PEP 440
        # Superseded PEP 563 -> Active PEP 649
        # Older PEP 302 -> Active PEP 451
        # =====================================================================
        _q("pep_cal_06", "cal", "supersession", "What is the current standard Python version identification and dependency specification scheme (superseding PEP 386)?", A, ["pep-0440"], ["440"], ["verlib", "NormalizedVersion"]),
        _q("pep_cal_07", "cal", "supersession", "How does Python defer evaluation of annotations under the current accepted specification replacing PEP 563?", A, ["pep-0649"], ["__annotate__"], ["from __future__ import annotations"]),
        _q("pep_cal_08", "cal", "supersession", "What object does the modern Python import system (PEP 451) return from finders instead of a raw loader?", A, ["pep-0451"], ["ModuleSpec"], ["find_module"]),
        _q("pep_cal_09", "cal", "supersession", "Which operator in PEP 440 denotes a compatible release clause for Python dependency versions?", A, ["pep-0440"], ["~="], ["verlib"]),

        _q("pep_t14", "test", "supersession", "What is the current Python version comparison and dependency specification standard?", A, ["pep-0440"], ["440"], ["NormalizedVersion", "verlib"]),
        _q("pep_t15", "test", "supersession", "Which operator in Python version specifiers performs arbitrary string equality matching?", A, ["pep-0440"], ["==="], ["NormalizedVersion"]),
        _q("pep_t16", "test", "supersession", "How does Python's active version specification support private or downstream local version identifiers?", A, ["pep-0440"], ["local version"], ["NormalizedVersion"]),
        _q("pep_t17", "test", "supersession", "What mechanism does the current Python annotation evaluation specification use to evaluate annotations lazily?", A, ["pep-0649"], ["__annotate__"], ["from __future__ import annotations"]),
        _q("pep_t18", "test", "supersession", "Which format enum values does PEP 649 define for retrieving deferred annotations?", A, ["pep-0649"], ["VALUE"], ["from __future__ import annotations"]),
        _q("pep_t19", "test", "supersession", "In the modern Python import protocol replacing PEP 302, which finder method returns a ModuleSpec?", A, ["pep-0451"], ["find_spec"], ["find_module"]),
        _q("pep_t20", "test", "supersession", "In the modern Python import protocol, which two loader methods replace load_module?", A, ["pep-0451"], ["create_module", "exec_module"], ["load_module"]),
        _q("pep_t21", "test", "supersession", "In modern Python typing (Python 3.9+), how should generic standard collections like lists and dicts be annotated?", A, ["pep-0585"], ["list["], []),
        _q("pep_t22", "test", "supersession", "In Python 3.10+, what operator syntax replaces typing.Union[X, Y] for union types?", A, ["pep-0604"], ["X | Y"], []),
        _q("pep_t23", "test", "supersession", "How does PEP 440 handle version epochs when a project changes its versioning scheme?", A, ["pep-0440"], ["epoch"], ["verlib"]),

        # =====================================================================
        # REAL VERSION-SCOPED CONDITIONAL QUERIES (12: 4 cal, 8 test)
        # Unspecified Python version -> multiple active version-scoped PEPs (3.11 / 3.12 / 3.13)
        # =====================================================================
        _q("pep_cal_10", "cal", "scope_conditional", "Who is the Python release manager for the Python release schedule?", C, ["pep-0664", "pep-0693", "pep-0719"], ["3.11", "3.12"]),
        _q("pep_cal_11", "cal", "scope_conditional", "What is the final release date in the Python release schedule?", C, ["pep-0664", "pep-0693", "pep-0719"], ["2022-10-24", "2023-10-02"]),
        _q("pep_cal_12", "cal", "scope_conditional", "When did Python development begin according to the Python release schedules?", C, ["pep-0664", "pep-0693", "pep-0719"], ["3.11", "3.12"]),
        _q("pep_cal_13", "cal", "scope_conditional", "When was beta 1 released across the Python release schedules?", C, ["pep-0664", "pep-0693", "pep-0719"], ["beta 1"]),

        _q("pep_t24", "test", "scope_conditional", "What is the official final release date for a Python 3.x release?", C, ["pep-0664", "pep-0693", "pep-0719"], ["final"]),
        _q("pep_t25", "test", "scope_conditional", "When does alpha 1 ship in the Python release schedule?", C, ["pep-0664", "pep-0693", "pep-0719"], ["alpha 1"]),
        _q("pep_t26", "test", "scope_conditional", "When was release candidate 1 scheduled in the Python release schedule?", C, ["pep-0664", "pep-0693", "pep-0719"], ["candidate 1"]),
        _q("pep_t27", "test", "scope_conditional", "Who served as the Release Manager across the active Python release schedule PEPs?", C, ["pep-0664", "pep-0693", "pep-0719"], ["Thomas Wouters"]),
        _q("pep_t28", "test", "scope_conditional", "What are the bugfix release dates listed in the Python release schedules?", C, ["pep-0693", "pep-0719"], ["3.12", "3.13"]),
        _q("pep_t29", "test", "scope_conditional", "When did feature freeze at beta 1 occur in the Python release schedules?", C, ["pep-0664", "pep-0693", "pep-0719"], ["beta 1"]),
        _q("pep_t30", "test", "scope_conditional", "What are the alpha 7 dates in the Python release schedules?", C, ["pep-0664", "pep-0693", "pep-0719"], ["alpha 7"]),
        _q("pep_t31", "test", "scope_conditional", "How long is the full bugfix support window across Python versions under the annual release cycle?", C, ["pep-0602", "pep-0719"], ["support"]),

        # =====================================================================
        # REAL UNANSWERABLE QUERIES (16: 5 cal, 11 test)
        # Real Python/tooling specs NOT present in the 18-PEP corpus
        # =====================================================================
        _q("pep_cal_14", "cal", "unanswerable", "Under PEP 703, what CPython configure flag disables the Global Interpreter Lock (GIL)?", X, []),
        _q("pep_cal_15", "cal", "unanswerable", "According to PEP 634, how do guard clauses work inside structural pattern matching match/case blocks?", X, []),
        _q("pep_cal_16", "cal", "unanswerable", "In PEP 572, what are the scoping rules for the walrus assignment expression operator := inside comprehensions?", X, []),
        _q("pep_cal_17", "cal", "unanswerable", "Under PEP 723, what comment block syntax declares inline script metadata dependencies?", X, []),
        _q("pep_cal_18", "cal", "unanswerable", "Who is the release manager for Python 3.16 and when is its final release scheduled?", X, []),

        _q("pep_t32", "test", "unanswerable", "Under PEP 703, how does biased reference counting prevent contention in free-threaded CPython?", X, []),
        _q("pep_t33", "test", "unanswerable", "What syntax does PEP 654 introduce for ExceptionGroup and except* handlers?", X, []),
        _q("pep_t34", "test", "unanswerable", "According to PEP 695, how are type parameter lists written using square brackets on generic functions?", X, []),
        _q("pep_t35", "test", "unanswerable", "Under PEP 750, how do template strings (t-strings) differ from f-strings?", X, []),
        _q("pep_t36", "test", "unanswerable", "In Django ORM, what is the difference between select_related and prefetch_related?", X, []),
        _q("pep_t37", "test", "unanswerable", "How does Rust Cargo resolve SemVer caret dependencies inside Cargo.lock?", X, []),
        _q("pep_t38", "test", "unanswerable", "What is the maximum pod eviction timeout in Kubernetes 1.31 kube-controller-manager?", X, []),
        _q("pep_t39", "test", "unanswerable", "Under PEP 498, how are format specifiers evaluated inside literal string interpolation f-strings?", X, []),
        _q("pep_t40", "test", "unanswerable", "According to PEP 557, what parameters does the @dataclass decorator accept by default?", X, []),
        _q("pep_t41", "test", "unanswerable", "In PEP 680, which function inside tomllib parses a UTF-8 TOML string from memory?", X, []),
        _q("pep_t42", "test", "unanswerable", "What is the AWS Lambda maximum ephemeral storage limit in /tmp?", X, []),
    ]


def main() -> None:
    queries = build_queries()
    out_path = Path("data/benchmarks/pep_real_world_60.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": "PEP-RealWorld-60",
        "description": "Author-independent 60-query benchmark over 18 official unedited Python PEPs (python/peps) with 100% auto-extracted metadata.",
        "corpus_dir": "data/real_world_corpus/python_peps",
        "n_total": len(queries),
        "n_cal": sum(1 for q in queries if q["split"] == "cal"),
        "n_test": sum(1 for q in queries if q["split"] == "test"),
        "queries": queries,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(queries)} queries (cal={payload['n_cal']}, test={payload['n_test']}) -> {out_path}")


if __name__ == "__main__":
    main()
