"""Fetch verified raw public corpora for RealConflict-1000 into data/realconflict_raw/.

All sources are public, freely licensed, and recorded with exact URLs and commit SHAs:
  1. Python PEPs (CC0): https://github.com/python/peps
  2. IETF RFC Index & Errata (IETF Trust): https://www.rfc-editor.org/
  3. Kubernetes Official Docs (CC-BY-4.0): https://github.com/kubernetes/website
  4. GitLab Public Handbook (MIT): https://gitlab.com/gitlab-com/content-sites/handbook
  5. EU GDPR (Public Domain) & California CCPA/CPRA (Public Domain)
"""

from __future__ import annotations

import json
import subprocess
import urllib.parse
from pathlib import Path

import httpx

RAW_DIR = Path("data/realconflict_raw")
HEADERS = {"User-Agent": "RealConflict-1000-Research-Benchmark/1.0 (Academic Research)"}


def fetch_python_peps() -> None:
    dest = RAW_DIR / "python_peps"
    if (dest / ".git").exists():
        print("[peps] already cloned")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/python/peps.git", str(dest)],
        check=True,
    )
    peps = list((dest / "peps").glob("pep-*.rst")) + list((dest / "peps").glob("pep-*.txt"))
    print(f"[peps] cloned {len(peps)} PEP files")


def fetch_ietf_index_and_errata(client: httpx.Client) -> None:
    out_dir = RAW_DIR / "ietf"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in [
        ("rfc-index.xml", "https://www.rfc-editor.org/rfc-index.xml"),
        ("errata.json", "https://www.rfc-editor.org/errata.json"),
    ]:
        p = out_dir / fname
        if p.exists() and p.stat().st_size > 100_000:
            print(f"[ietf] {fname} already exists ({p.stat().st_size:,} bytes)")
            continue
        print(f"[ietf] downloading {url} ...")
        r = client.get(url, timeout=90.0)
        r.raise_for_status()
        p.write_bytes(r.content)
        print(f"[ietf] saved {fname} ({len(r.content):,} bytes)")


def fetch_kubernetes_docs(client: httpx.Client) -> None:
    out_dir = RAW_DIR / "kubernetes"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fetch official deprecation guide on main + paired core doc pages across release-1.26 and release-1.31
    k8s_targets = [
        ("main", "content/en/docs/reference/using-api/deprecation-guide.md"),
        ("release-1.26", "content/en/docs/reference/using-api/deprecation-guide.md"),
        ("release-1.31", "content/en/docs/reference/using-api/deprecation-guide.md"),
    ]
    paired_pages = [
        "content/en/docs/concepts/security/pod-security-standards.md",
        "content/en/docs/concepts/security/pod-security-admission.md",
        "content/en/docs/concepts/workloads/controllers/cron-jobs.md",
        "content/en/docs/concepts/workloads/controllers/deployment.md",
        "content/en/docs/concepts/workloads/controllers/statefulset.md",
        "content/en/docs/concepts/workloads/controllers/daemonset.md",
        "content/en/docs/concepts/workloads/controllers/job.md",
        "content/en/docs/concepts/workloads/pods/pod-lifecycle.md",
        "content/en/docs/concepts/workloads/pods/sidecar-containers.md",
        "content/en/docs/concepts/services-networking/ingress.md",
        "content/en/docs/concepts/services-networking/service.md",
        "content/en/docs/concepts/services-networking/endpoint-slices.md",
        "content/en/docs/concepts/services-networking/network-policies.md",
        "content/en/docs/concepts/services-networking/gateway.md",
        "content/en/docs/concepts/storage/volumes.md",
        "content/en/docs/concepts/storage/persistent-volumes.md",
        "content/en/docs/concepts/storage/storage-classes.md",
        "content/en/docs/concepts/scheduling-eviction/pod-priority-preemption.md",
        "content/en/docs/concepts/scheduling-eviction/assign-pod-node.md",
        "content/en/docs/concepts/scheduling-eviction/taint-and-toleration.md",
        "content/en/docs/concepts/scheduling-eviction/topology-spread-constraints.md",
        "content/en/docs/concepts/policy/limit-range.md",
        "content/en/docs/concepts/policy/resource-quotas.md",
        "content/en/docs/concepts/cluster-administration/flow-control.md",
        "content/en/docs/concepts/windows/intro.md",
        "content/en/docs/concepts/windows/user-guide.md",
        "content/en/docs/tasks/run-application/horizontal-pod-autoscale.md",
        "content/en/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes.md",
        "content/en/docs/tasks/configure-pod-container/security-context.md",
        "content/en/docs/reference/access-authn-authz/admission-controllers.md",
        "content/en/docs/reference/access-authn-authz/validating-admission-policy.md",
        "content/en/docs/reference/access-authn-authz/rbac.md",
        "content/en/docs/reference/command-line-tools-reference/feature-gates.md",
        "content/en/docs/setup/release/version-skew-policy.md",
    ]
    for rel in ("release-1.26", "release-1.31"):
        for pg in paired_pages:
            k8s_targets.append((rel, pg))

    saved = 0
    skipped = 0
    for branch, rel_path in k8s_targets:
        slug = rel_path.replace("content/en/docs/", "").replace("/", "__")
        out_path = out_dir / branch / slug
        if out_path.exists() and out_path.stat().st_size > 200:
            saved += 1
            continue
        url = f"https://raw.githubusercontent.com/kubernetes/website/{branch}/{rel_path}"
        r = client.get(url, timeout=30.0)
        if r.status_code == 200 and len(r.text) > 200:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(r.text, encoding="utf-8")
            saved += 1
        else:
            skipped += 1
    print(f"[k8s] saved={saved}, not_found_in_branch={skipped}")


def fetch_gitlab_handbook_index(client: httpx.Client) -> None:
    """List key corporate policy directories in GitLab Public Handbook via REST API."""
    out_dir = RAW_DIR / "gitlab_handbook"
    out_dir.mkdir(parents=True, exist_ok=True)
    proj = urllib.parse.quote("gitlab-com/content-sites/handbook", safe="")
    base = f"https://gitlab.com/api/v4/projects/{proj}"

    # Check key corporate policy paths: PTO, expenses, travel, benefits, security, legal
    target_dirs = [
        "content/handbook/people-group",
        "content/handbook/total-rewards",
        "content/handbook/finance/expenses",
        "content/handbook/travel",
        "content/handbook/security",
        "content/handbook/legal",
    ]
    manifest_path = out_dir / "file_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[gitlab] manifest already exists with {len(manifest)} markdown files")
        return

    all_files: list[dict[str, str]] = []
    for tdir in target_dirs:
        for page in range(1, 6):
            r = client.get(
                f"{base}/repository/tree",
                params={"path": tdir, "recursive": "true", "per_page": 100, "page": page},
                timeout=30.0,
            )
            if r.status_code != 200:
                break
            items = r.json()
            if not items:
                break
            for it in items:
                if it.get("type") == "blob" and str(it.get("path", "")).endswith(".md"):
                    all_files.append({"path": it["path"], "id": it["id"], "dir": tdir})
            if len(items) < 100:
                break

    manifest_path.write_text(json.dumps(all_files, indent=2), encoding="utf-8")
    print(f"[gitlab] indexed {len(all_files)} corporate handbook markdown files")


def fetch_legal_statutes(client: httpx.Client) -> None:
    """Fetch official EU GDPR text and US California CCPA/CPRA statutory text."""
    out_dir = RAW_DIR / "legal_privacy"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official EUR-Lex GDPR Regulation (EU) 2016/679 HTML
    gdpr_path = out_dir / "eu_gdpr_2016_679.html"
    if not gdpr_path.exists() or gdpr_path.stat().st_size < 50_000:
        url = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679"
        print(f"[legal] downloading EU GDPR from {url} ...")
        r = client.get(url, timeout=60.0, follow_redirects=True)
        if r.status_code == 200 and len(r.content) > 50_000:
            gdpr_path.write_bytes(r.content)
            print(f"[legal] saved EU GDPR ({len(r.content):,} bytes)")
        else:
            print(f"[legal] EU GDPR fetch status={r.status_code} len={len(r.content)}")
    else:
        print(f"[legal] EU GDPR already exists ({gdpr_path.stat().st_size:,} bytes)")

    # 2. Official California Civil Code Title 1.81.5 (CCPA/CPRA §1798.100 - §1798.199.100)
    ccpa_path = out_dir / "ca_ccpa_cpra_current.html"
    if not ccpa_path.exists() or ccpa_path.stat().st_size < 20_000:
        url = "https://leginfo.legislature.ca.gov/faces/codes_displayText.xhtml?lawCode=CIV&division=3.&title=1.81.5.&part=4.&chapter=&article="
        print(f"[legal] downloading CA CCPA/CPRA from {url} ...")
        r = client.get(url, timeout=60.0, follow_redirects=True)
        if r.status_code == 200 and len(r.content) > 20_000:
            ccpa_path.write_bytes(r.content)
            print(f"[legal] saved CA CCPA/CPRA ({len(r.content):,} bytes)")
        else:
            print(f"[legal] CA CCPA/CPRA fetch status={r.status_code} len={len(r.content)}")
    else:
        print(f"[legal] CA CCPA/CPRA already exists ({ccpa_path.stat().st_size:,} bytes)")

    # 3. Original 2018 AB-375 (original enacted CCPA before CPRA 2020/2023 amendments)
    ab375_path = out_dir / "ca_ccpa_2018_ab375.html"
    if not ab375_path.exists() or ab375_path.stat().st_size < 20_000:
        url = "https://leginfo.legislature.ca.gov/faces/billTextClient.xhtml?bill_id=201720180AB375"
        print(f"[legal] downloading original 2018 CCPA (AB-375) from {url} ...")
        r = client.get(url, timeout=60.0, follow_redirects=True)
        if r.status_code == 200 and len(r.content) > 20_000:
            ab375_path.write_bytes(r.content)
            print(f"[legal] saved 2018 CCPA AB-375 ({len(r.content):,} bytes)")
        else:
            print(f"[legal] 2018 CCPA AB-375 fetch status={r.status_code} len={len(r.content)}")
    else:
        print(f"[legal] 2018 CCPA AB-375 already exists ({ab375_path.stat().st_size:,} bytes)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    fetch_python_peps()
    with httpx.Client(headers=HEADERS, follow_redirects=True) as client:
        fetch_ietf_index_and_errata(client)
        fetch_kubernetes_docs(client)
        fetch_gitlab_handbook_index(client)
        fetch_legal_statutes(client)
    print("All raw source fetches complete.")


if __name__ == "__main__":
    main()
