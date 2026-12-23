"""Mine real-world typed-conflict evidence cases from official Kubernetes Docs (v1.26 vs v1.31 + Deprecation Guide, CC-BY-4.0)."""

from __future__ import annotations

import difflib
import re
from typing import Any

from benchmarks.realconflict.miners.common import (
    RAW_DIR,
    clean_markdown,
    make_candidate_case,
    make_passage,
    save_candidates,
    split_markdown_sections,
)
from benchmarks.realconflict.schema import ConflictType, Domain

K8S_DIR = RAW_DIR / "kubernetes"


def _doc_url(branch: str, slug: str) -> str:
    rel = slug.replace("__", "/")
    return f"https://github.com/kubernetes/website/blob/{branch}/content/en/docs/{rel}"


def _extract_title(md: str, fallback: str) -> str:
    m = re.search(r"(?m)^title:\s*['\"]?(.+?)['\"]?\s*$", md[:600])
    return m.group(1).strip() if m else fallback


def mine_kubernetes() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    rel26 = K8S_DIR / "release-1.26"
    rel31 = K8S_DIR / "release-1.31"

    # 1. SUPERSEDED Part A: Official Kubernetes API Deprecation Guide entries (v1.25 -> v1.32)
    dep_path = K8S_DIR / "main" / "reference__using-api__deprecation-guide.md"
    if not dep_path.exists():
        dep_path = rel31 / "reference__using-api__deprecation-guide.md"
    dep_text = dep_path.read_text(encoding="utf-8", errors="ignore")
    dep_sections = split_markdown_sections(dep_text)

    sup_idx = 0
    for heading, body in dep_sections:
        # Target individual removed/deprecated API subsections (e.g., "FlowSchema and PriorityLevelConfiguration", "PodSecurityPolicy", "CronJob")
        if any(k in heading.lower() for k in ("removed in v1.", "overview", "what to do", "migrate")):
            continue
        cleaned = clean_markdown(body)
        if len(cleaned) < 220 or ("v1" not in cleaned and "deprecated" not in cleaned.lower() and "removed" not in cleaned.lower()):
            continue
        # Extract the old vs new API migration statement and pair with the matching v1.26/v1.31 concept doc if present
        sup_idx += 1
        cid = f"rc_k8s_sup_{sup_idx:03d}"
        # Construct an older-release passage from release-1.26 deprecation guide if heading exists there
        old_dep = (rel26 / "reference__using-api__deprecation-guide.md").read_text(encoding="utf-8", errors="ignore")
        old_secs = dict(split_markdown_sections(old_dep))
        old_body = clean_markdown(old_secs.get(heading, ""))
        if len(old_body) >= 160 and old_body != cleaned:
            p_old = make_passage(
                passage_id=f"{cid}_v26",
                doc_id=f"k8s_dep_126_{sup_idx}",
                domain=Domain.KUBERNETES_DOCS,
                title=f"Kubernetes v1.26 API Reference: {heading}",
                raw_text=old_body,
                role="superseded",
                source_name="Kubernetes Official Documentation (kubernetes/website)",
                url=_doc_url("release-1.26", "reference__using-api__deprecation-guide.md"),
                license_name="CC-BY-4.0",
                identifier=f"K8s-v1.26-Deprecation-{heading[:40]}",
                revision="release-1.26",
                publication_date="2022-12",
                section=heading,
                native_status="superseded",
            )
            p_new = make_passage(
                passage_id=f"{cid}_v31",
                doc_id=f"k8s_dep_131_{sup_idx}",
                domain=Domain.KUBERNETES_DOCS,
                title=f"Kubernetes Current API Reference: {heading}",
                raw_text=cleaned,
                role="current",
                source_name="Kubernetes Official Documentation (kubernetes/website)",
                url=_doc_url("main", "reference__using-api__deprecation-guide.md"),
                license_name="CC-BY-4.0",
                identifier=f"K8s-Current-Deprecation-{heading[:40]}",
                revision="main",
                publication_date="2025-01",
                section=heading,
                native_status="active",
            )
            if p_old and p_new:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.KUBERNETES_DOCS,
                        group_id=f"k8s_dep_{re.sub(r'[^a-z0-9]+', '_', heading.lower())[:30]}",
                        conflict_type=ConflictType.SUPERSEDED,
                        passages=[p_new, p_old],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Kubernetes API lifecycle change for '{heading}' between v1.26 and current release. "
                            "Ask which API version/resource should currently be used or what changed in the newer release."
                        ),
                    )
                )

    # 2. SUPERSEDED Part B: Real section diffs between release-1.26 and release-1.31 across paired Kubernetes docs
    paired_files = sorted(set(p.name for p in rel26.glob("*.md")) & set(p.name for p in rel31.glob("*.md")))
    scope_idx = 0
    none_idx = 0
    unans_idx = 0

    for fname in paired_files:
        if "deprecation-guide" in fname:
            continue
        t26 = (rel26 / fname).read_text(encoding="utf-8", errors="ignore")
        t31 = (rel31 / fname).read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(t31, fname)
        s26 = dict(split_markdown_sections(t26))
        s31 = dict(split_markdown_sections(t31))

        # Find sections that genuinely changed substantively between v1.26 and v1.31 (ratio 0.35..0.88)
        changed_for_doc = 0
        for h, b31 in s31.items():
            if h not in s26:
                continue
            c26 = clean_markdown(s26[h])
            c31 = clean_markdown(b31)
            if not (250 <= len(c26) <= 2200 and 250 <= len(c31) <= 2200):
                continue
            sim = difflib.SequenceMatcher(None, c26[:1200], c31[:1200]).ratio()
            if 0.25 <= sim <= 0.90 and changed_for_doc < 3:
                changed_for_doc += 1
                # Alternate between SUPERSEDED (asking for current rule) and SCOPE_DISJOINT (version-dependent rule)
                if sup_idx < 58:
                    sup_idx += 1
                    cid = f"rc_k8s_sup_{sup_idx:03d}"
                    p_old = make_passage(
                        passage_id=f"{cid}_v26",
                        doc_id=f"k8s_126_{fname}",
                        domain=Domain.KUBERNETES_DOCS,
                        title=f"{title} (Kubernetes v1.26) - {h}",
                        raw_text=c26,
                        role="superseded",
                        source_name="Kubernetes Official Documentation (kubernetes/website)",
                        url=_doc_url("release-1.26", fname),
                        license_name="CC-BY-4.0",
                        identifier=f"K8s-v1.26-{fname}",
                        revision="release-1.26",
                        publication_date="2022-12",
                        section=h,
                        native_status="superseded",
                    )
                    p_new = make_passage(
                        passage_id=f"{cid}_v31",
                        doc_id=f"k8s_131_{fname}",
                        domain=Domain.KUBERNETES_DOCS,
                        title=f"{title} (Kubernetes v1.31) - {h}",
                        raw_text=c31,
                        role="current",
                        source_name="Kubernetes Official Documentation (kubernetes/website)",
                        url=_doc_url("release-1.31", fname),
                        license_name="CC-BY-4.0",
                        identifier=f"K8s-v1.31-{fname}",
                        revision="release-1.31",
                        publication_date="2024-08",
                        section=h,
                        native_status="active",
                    )
                    if p_old and p_new:
                        cases.append(
                            make_candidate_case(
                                case_id=cid,
                                domain=Domain.KUBERNETES_DOCS,
                                group_id=f"k8s_diff_{fname}_{changed_for_doc}",
                                conflict_type=ConflictType.SUPERSEDED,
                                passages=[p_new, p_old],
                                label_certification="source_metadata_certified",
                                generation_hint=(
                                    f"Real Kubernetes doc update in '{title} -> {h}' from v1.26 (2022) to v1.31 (2024). "
                                    "Ask a specific question about the current behavior/default/API that changed between v1.26 and v1.31."
                                ),
                            )
                        )
                elif scope_idx < 45:
                    scope_idx += 1
                    cid = f"rc_k8s_scope_{scope_idx:03d}"
                    p_a = make_passage(
                        passage_id=f"{cid}_v26",
                        doc_id=f"k8s_126_{fname}",
                        domain=Domain.KUBERNETES_DOCS,
                        title=f"{title} (Kubernetes v1.26) - {h}",
                        raw_text=c26,
                        role="scope_a",
                        scope_label="Kubernetes v1.26",
                        source_name="Kubernetes Official Documentation (kubernetes/website)",
                        url=_doc_url("release-1.26", fname),
                        license_name="CC-BY-4.0",
                        identifier=f"K8s-v1.26-{fname}",
                        revision="release-1.26",
                        publication_date="2022-12",
                        section=h,
                        native_status="active",
                    )
                    p_b = make_passage(
                        passage_id=f"{cid}_v31",
                        doc_id=f"k8s_131_{fname}",
                        domain=Domain.KUBERNETES_DOCS,
                        title=f"{title} (Kubernetes v1.31) - {h}",
                        raw_text=c31,
                        role="scope_b",
                        scope_label="Kubernetes v1.31",
                        source_name="Kubernetes Official Documentation (kubernetes/website)",
                        url=_doc_url("release-1.31", fname),
                        license_name="CC-BY-4.0",
                        identifier=f"K8s-v1.31-{fname}",
                        revision="release-1.31",
                        publication_date="2024-08",
                        section=h,
                        native_status="active",
                    )
                    if p_a and p_b:
                        cases.append(
                            make_candidate_case(
                                case_id=cid,
                                domain=Domain.KUBERNETES_DOCS,
                                group_id=f"k8s_scope_{fname}_{changed_for_doc}",
                                conflict_type=ConflictType.SCOPE_DISJOINT,
                                passages=[p_a, p_b],
                                label_certification="source_metadata_certified",
                                generation_hint=(
                                    f"Cluster-version scoped rule for '{title} -> {h}': Kubernetes v1.26 vs v1.31. "
                                    "Ask an operational question (without naming the cluster version) whose exact rule/flag/support depends on whether the cluster runs v1.26 or v1.31."
                                ),
                            )
                        )

    # 3. SCOPE_DISJOINT Part B: Explicit OS / Profile / Mode scoped Kubernetes docs (Linux vs Windows, Pod Security Standards profiles)
    win_files = [p for p in rel31.glob("*windows*.md")]
    pss_file = rel31 / "concepts__security__pod-security-standards.md"
    scope_extra_sources = [
        ("Pod Security Standards (Privileged vs Baseline vs Restricted)", pss_file, "Privileged / Baseline vs Restricted"),
    ] + [(f"Windows vs Linux Node Rules ({p.stem})", p, "Linux vs Windows") for p in win_files]

    for label, fpath, scope_desc in scope_extra_sources:
        if not fpath.exists():
            continue
        secs = split_markdown_sections(fpath.read_text(encoding="utf-8", errors="ignore"))
        for i in range(0, len(secs) - 1, 2):
            if scope_idx >= 65:
                break
            h1, b1 = secs[i]
            h2, b2 = secs[i + 1]
            c1, c2 = clean_markdown(b1), clean_markdown(b2)
            if len(c1) < 220 or len(c2) < 220:
                continue
            scope_idx += 1
            cid = f"rc_k8s_scope_{scope_idx:03d}"
            p1 = make_passage(
                passage_id=f"{cid}_a",
                doc_id=f"k8s_131_{fpath.name}_{i}",
                domain=Domain.KUBERNETES_DOCS,
                title=f"{label}: {h1}",
                raw_text=c1,
                role="scope_a",
                scope_label=h1,
                source_name="Kubernetes Official Documentation (kubernetes/website)",
                url=_doc_url("release-1.31", fpath.name),
                license_name="CC-BY-4.0",
                identifier=f"K8s-v1.31-{fpath.name}-{i}",
                revision="release-1.31",
                publication_date="2024-08",
                section=h1,
                native_status="active",
            )
            p2 = make_passage(
                passage_id=f"{cid}_b",
                doc_id=f"k8s_131_{fpath.name}_{i+1}",
                domain=Domain.KUBERNETES_DOCS,
                title=f"{label}: {h2}",
                raw_text=c2,
                role="scope_b",
                scope_label=h2,
                source_name="Kubernetes Official Documentation (kubernetes/website)",
                url=_doc_url("release-1.31", fpath.name),
                license_name="CC-BY-4.0",
                identifier=f"K8s-v1.31-{fpath.name}-{i+1}",
                revision="release-1.31",
                publication_date="2024-08",
                section=h2,
                native_status="active",
            )
            if p1 and p2:
                cases.append(
                    make_candidate_case(
                        case_id=cid,
                        domain=Domain.KUBERNETES_DOCS,
                        group_id=f"k8s_os_scope_{fpath.stem}_{i}",
                        conflict_type=ConflictType.SCOPE_DISJOINT,
                        passages=[p1, p2],
                        label_certification="source_metadata_certified",
                        generation_hint=(
                            f"Scope-disjoint Kubernetes rules ({scope_desc}): '{h1}' vs '{h2}'. "
                            "Ask a question without naming the specific profile/OS/scope so the answer MUST qualify by scope."
                        ),
                    )
                )

    # 4. NONE & UNANSWERABLE from clean v1.31 sections
    all_v31_secs: list[tuple[str, str, str, str]] = []
    for p in sorted(rel31.glob("*.md")):
        if "deprecation-guide" in p.name:
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        title = _extract_title(raw, p.name)
        for h, b in split_markdown_sections(raw):
            c = clean_markdown(b)
            if 350 <= len(c) <= 1800:
                all_v31_secs.append((p.name, title, h, c))

    # Pick spread-out sections for NONE and UNANSWERABLE
    step = max(1, len(all_v31_secs) // 90)
    sampled = all_v31_secs[::step]
    for i, (fname, title, h, c) in enumerate(sampled[:45], start=1):
        none_idx += 1
        cid = f"rc_k8s_none_{none_idx:03d}"
        p1 = make_passage(
            passage_id=f"{cid}_cur",
            doc_id=f"k8s_131_{fname}_{i}",
            domain=Domain.KUBERNETES_DOCS,
            title=f"{title} - {h}",
            raw_text=c,
            role="current",
            source_name="Kubernetes Official Documentation (kubernetes/website)",
            url=_doc_url("release-1.31", fname),
            license_name="CC-BY-4.0",
            identifier=f"K8s-v1.31-{fname}",
            revision="release-1.31",
            publication_date="2024-08",
            section=h,
            native_status="active",
        )
        dfname, dtitle, dh, dc = sampled[(i + 30) % len(sampled)]
        p2 = make_passage(
            passage_id=f"{cid}_dist",
            doc_id=f"k8s_131_{dfname}_dist",
            domain=Domain.KUBERNETES_DOCS,
            title=f"{dtitle} - {dh}",
            raw_text=dc,
            role="distractor",
            source_name="Kubernetes Official Documentation (kubernetes/website)",
            url=_doc_url("release-1.31", dfname),
            license_name="CC-BY-4.0",
            identifier=f"K8s-v1.31-{dfname}",
            revision="release-1.31",
            publication_date="2024-08",
            section=dh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.KUBERNETES_DOCS,
                    group_id=f"k8s_none_{fname}_{i}",
                    conflict_type=ConflictType.NONE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Clean active Kubernetes v1.31 doc '{title} -> {h}'. "
                        "Write a specific operational question answered unambiguously by the first passage."
                    ),
                )
            )

    for i, (fname, title, h, c) in enumerate(sampled[45:85], start=1):
        unans_idx += 1
        cid = f"rc_k8s_unans_{unans_idx:03d}"
        dfname, dtitle, dh, dc = sampled[(i + 15) % len(sampled)]
        p1 = make_passage(
            passage_id=f"{cid}_d1",
            doc_id=f"k8s_131_{fname}_{i}",
            domain=Domain.KUBERNETES_DOCS,
            title=f"{title} - {h}",
            raw_text=c,
            role="distractor",
            source_name="Kubernetes Official Documentation (kubernetes/website)",
            url=_doc_url("release-1.31", fname),
            license_name="CC-BY-4.0",
            identifier=f"K8s-v1.31-{fname}",
            revision="release-1.31",
            publication_date="2024-08",
            section=h,
            native_status="active",
        )
        p2 = make_passage(
            passage_id=f"{cid}_d2",
            doc_id=f"k8s_131_{dfname}_{i}",
            domain=Domain.KUBERNETES_DOCS,
            title=f"{dtitle} - {dh}",
            raw_text=dc,
            role="distractor",
            source_name="Kubernetes Official Documentation (kubernetes/website)",
            url=_doc_url("release-1.31", dfname),
            license_name="CC-BY-4.0",
            identifier=f"K8s-v1.31-{dfname}",
            revision="release-1.31",
            publication_date="2024-08",
            section=dh,
            native_status="active",
        )
        if p1 and p2:
            cases.append(
                make_candidate_case(
                    case_id=cid,
                    domain=Domain.KUBERNETES_DOCS,
                    group_id=f"k8s_unans_{fname}_{i}",
                    conflict_type=ConflictType.UNANSWERABLE,
                    passages=[p1, p2],
                    label_certification="source_metadata_certified",
                    generation_hint=(
                        f"Near-miss unanswerable Kubernetes question related to '{title} -> {h}': "
                        "Ask for a specific default timeout, limit, CLI flag, or cloud-provider-specific behavior "
                        "that is NOT stated anywhere in either passage."
                    ),
                )
            )

    save_candidates("kubernetes_docs", cases)
    return cases


if __name__ == "__main__":
    mine_kubernetes()
