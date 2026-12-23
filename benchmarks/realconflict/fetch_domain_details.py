"""Fetch targeted real-world documents & git histories for RealConflict-1000 miners:
  1. Official EU GDPR (Regulation 2016/679) XML from legislation.gov.uk
  2. GitLab Public Handbook corporate policy pages + real historical git commit revisions
  3. High-impact IETF RFC .txt files (Obsoletes pairs + Verified Technical Errata RFCs)
  4. Matched Wikipedia articles & historical revisions (for zero-confound Wikipedia domain)
"""

from __future__ import annotations

import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

RAW_DIR = Path("data/realconflict_raw")
HEADERS = {"User-Agent": "RealConflict-1000-Research-Benchmark/1.0 (https://github.com/dhariwal2792/deco-rag)"}


def fetch_eu_gdpr(client: httpx.Client) -> None:
    out = RAW_DIR / "legal_privacy" / "eu_gdpr_articles.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 100_000:
        arts = json.loads(out.read_text(encoding="utf-8"))
        print(f"[gdpr] already exists ({len(arts)} articles)")
        return

    # Fetch official EU GDPR Regulation (EU) 2016/679 articles 1..99 from gdpr-info.eu (public domain EU regulation text)
    def _fetch_art(num: int) -> dict | None:
        url = f"https://gdpr-info.eu/art-{num}-gdpr/"
        try:
            r = client.get(url, timeout=20.0)
            if r.status_code != 200:
                return None
            html = r.text
            # Extract title
            tm = re.search(r'<span class="dsgvo-title"[^>]*>(.*?)</span>', html, re.DOTALL)
            if not tm:
                tm = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.DOTALL)
            title = re.sub(r"<[^>]+>", " ", tm.group(1)).strip() if tm else f"Article {num}"
            title = re.sub(r"\s+", " ", title)
            # Extract article body inside entry-content
            bm = re.search(r'<div class="entry-content"[^>]*>(.*?)</div>\s*<!--', html, re.DOTALL)
            if not bm:
                bm = re.search(r'<div class="entry-content"[^>]*>(.*?)<div class="empfehlung', html, re.DOTALL)
            if not bm:
                bm = re.search(r'<div class="entry-content"[^>]*>(.*?)</article>', html, re.DOTALL)
            if not bm:
                return None
            body = bm.group(1)
            body = re.sub(r"<script[^>]*>.*?</script>", "", body, flags=re.DOTALL)
            body = re.sub(r"<style[^>]*>.*?</style>", "", body, flags=re.DOTALL)
            body = re.sub(r"</(?:p|li|div|h\d|tr)>", "\n", body, flags=re.IGNORECASE)
            body = re.sub(r"<[^>]+>", " ", body)
            body = re.sub(r"&nbsp;", " ", body)
            body = re.sub(r"&amp;", "&", body)
            body = re.sub(r"&quot;", '"', body)
            body = re.sub(r"&#8217;|&#8216;", "'", body)
            body = re.sub(r"&#8220;|&#8221;", '"', body)
            body = re.sub(r"&#8211;|&#8212;", "-", body)
            body = re.sub(r"[ \t]+", " ", body)
            body = re.sub(r"\n{3,}", "\n\n", body).strip()
            if len(body) < 80:
                return None
            return {
                "article": num,
                "identifier": f"GDPR Art. {num}",
                "title": title,
                "url": url,
                "text": body,
            }
        except Exception:
            return None

    articles: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_fetch_art, range(1, 100)):
            if res:
                articles.append(res)
    articles.sort(key=lambda x: x["article"])
    if len(articles) < 50:
        raise RuntimeError(f"Only fetched {len(articles)} GDPR articles")
    out.write_text(json.dumps(articles, indent=2), encoding="utf-8")
    print(f"[gdpr] saved {len(articles)} official EU GDPR articles -> {out}")


def fetch_gitlab_policies_and_history(client: httpx.Client) -> None:
    """Download real GitLab corporate policies (current + older git commit revisions)."""
    out_dir = RAW_DIR / "gitlab_handbook"
    manifest = json.loads((out_dir / "file_manifest.json").read_text(encoding="utf-8"))
    proj = urllib.parse.quote("gitlab-com/content-sites/handbook", safe="")
    base = f"https://gitlab.com/api/v4/projects/{proj}"

    # Prioritize country/entity benefits (for SCOPE_DISJOINT) and rich policy docs (HR, leave, security, legal)
    priority_paths: list[str] = []
    other_paths: list[str] = []
    for item in manifest:
        p = item["path"]
        low = p.lower()
        if any(
            k in low
            for k in [
                "general-and-entity-benefits",
                "time-off",
                "leave",
                "pto",
                "parental",
                "benefits",
                "compensation",
                "relocation",
                "offboarding",
                "onboarding",
                "code-of-business-conduct",
                "privacy",
                "security-operations",
                "acceptable-use",
                "access-management",
                "incident",
                "vulnerability",
                "data-classification",
                "vendor",
                "procurement",
                "travel",
                "expense",
            ]
        ):
            priority_paths.append(p)
        else:
            other_paths.append(p)

    selected = priority_paths[:90] + other_paths[:30]
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "policy_histories.json"

    if history_path.exists():
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        if len(hist) >= 60:
            print(f"[gitlab] already fetched {len(hist)} policy histories")
            return

    histories: list[dict] = []

    def _fetch_one(file_path: str) -> dict | None:
        enc = urllib.parse.quote(file_path, safe="")
        try:
            # Get recent commit list for this file (up to 30 commits)
            rc = client.get(
                f"{base}/repository/commits",
                params={"path": file_path, "per_page": 30},
                timeout=20.0,
            )
            if rc.status_code != 200:
                return None
            commits = rc.json()
            if not commits:
                return None
            latest_sha = commits[0]["id"]
            latest_date = commits[0].get("committed_date", "")[:10]

            # Fetch latest raw content
            r_new = client.get(
                f"{base}/repository/files/{enc}/raw",
                params={"ref": latest_sha},
                timeout=20.0,
            )
            if r_new.status_code != 200 or len(r_new.text) < 400:
                return None

            slug = file_path.replace("content/handbook/", "").replace("/", "__")
            (pages_dir / f"latest__{slug}").write_text(r_new.text, encoding="utf-8")

            rec: dict = {
                "path": file_path,
                "slug": slug,
                "latest_sha": latest_sha,
                "latest_date": latest_date,
                "latest_message": commits[0].get("title", ""),
                "num_commits_seen": len(commits),
                "url": f"https://gitlab.com/gitlab-com/content-sites/handbook/-/blob/{latest_sha}/{file_path}",
            }

            # If file has historical commits (>= 3 commits, older by at least ~6 months), also fetch oldest commit in window
            if len(commits) >= 3:
                old_c = commits[-1]
                old_sha = old_c["id"]
                old_date = old_c.get("committed_date", "")[:10]
                if old_sha != latest_sha and old_date != latest_date:
                    r_old = client.get(
                        f"{base}/repository/files/{enc}/raw",
                        params={"ref": old_sha},
                        timeout=20.0,
                    )
                    if r_old.status_code == 200 and len(r_old.text) >= 400 and r_old.text != r_new.text:
                        (pages_dir / f"old__{slug}").write_text(r_old.text, encoding="utf-8")
                        rec["old_sha"] = old_sha
                        rec["old_date"] = old_date
                        rec["old_url"] = f"https://gitlab.com/gitlab-com/content-sites/handbook/-/blob/{old_sha}/{file_path}"
            return rec
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_fetch_one, p) for p in selected]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                histories.append(res)

    histories.sort(key=lambda x: x["path"])
    history_path.write_text(json.dumps(histories, indent=2), encoding="utf-8")
    with_hist = sum(1 for h in histories if "old_sha" in h)
    print(f"[gitlab] fetched {len(histories)} pages ({with_hist} with historical revision pairs)")


def fetch_selected_ietf_rfcs(client: httpx.Client) -> None:
    """Select and download ~160 high-value Standards-Track RFCs covering Obsoletes pairs + Verified Errata."""
    ietf_dir = RAW_DIR / "ietf"
    txt_dir = ietf_dir / "rfcs"
    txt_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(ietf_dir / "rfc-index.xml")
    ns = {"r": "https://www.rfc-editor.org/rfc-index"}
    entries: dict[str, dict] = {}
    for e in tree.findall("r:rfc-entry", ns):
        doc_id = e.findtext("r:doc-id", "", ns)
        if not doc_id.startswith("RFC"):
            continue
        num = int(doc_id[3:])
        title = (e.findtext("r:title", "", ns) or "").strip()
        status = (e.findtext("r:current-status", "", ns) or "").strip()
        year = (e.findtext("r:date/r:year", "", ns) or "").strip()
        month = (e.findtext("r:date/r:month", "", ns) or "").strip()
        obs = [int(x.text[3:]) for x in e.findall("r:obsoletes/r:doc-id", ns) if x.text and x.text.startswith("RFC")]
        upd = [int(x.text[3:]) for x in e.findall("r:updates/r:doc-id", ns) if x.text and x.text.startswith("RFC")]
        abstract = " ".join(" ".join(p.itertext()).strip() for p in e.findall("r:abstract/r:p", ns))
        entries[str(num)] = {
            "num": num,
            "doc_id": doc_id,
            "title": title,
            "status": status,
            "year": year,
            "month": month,
            "obsoletes": obs,
            "updates": upd,
            "abstract": abstract,
        }

    # 1. Pick high-impact Standards-Track 1-to-1 or clean Obsoletes pairs (post-2000 newer RFCs)
    obs_pairs: list[tuple[int, int]] = []
    # Well-known anchor RFCs first, then recent Standards-Track obsoletions
    priority_newer = [
        8446, 9110, 9112, 9113, 9114, 9293, 8200, 8259, 6749, 7519,
        8555, 6455, 5321, 5322, 6265, 7230, 7231, 7232, 7233, 7234,
        7235, 9111, 8996, 8705, 9000, 9051, 8414, 9499, 9595, 8615,
        8949, 8879, 8792, 8659, 8546, 8499, 8305, 8174, 7931, 7807,
        9457, 9325, 9205, 9162, 9147, 9106, 9076, 9052, 8986, 8954,
        8915, 8894, 8866, 8825, 8773, 8701, 8693, 8628, 8610, 8589,
    ]
    seen_pairs: set[tuple[int, int]] = set()
    for new_num in priority_newer:
        rec = entries.get(str(new_num))
        if not rec or not rec["obsoletes"]:
            continue
        for old_num in rec["obsoletes"]:
            if str(old_num) in entries and (old_num, new_num) not in seen_pairs:
                obs_pairs.append((old_num, new_num))
                seen_pairs.add((old_num, new_num))

    # Fill up to 70 clean Standards-Track obsoletes pairs from 2015-2025
    for rec in sorted(entries.values(), key=lambda x: -x["num"]):
        if len(obs_pairs) >= 75:
            break
        if "STANDARD" not in rec["status"] or not rec["obsoletes"]:
            continue
        if not rec["year"].isdigit() or int(rec["year"]) < 2015:
            continue
        if len(rec["obsoletes"]) > 2:
            continue
        old_num = rec["obsoletes"][0]
        if str(old_num) in entries and (old_num, rec["num"]) not in seen_pairs:
            obs_pairs.append((old_num, rec["num"]))
            seen_pairs.add((old_num, rec["num"]))

    # 2. Pick RFCs with clean Verified / Held Technical Errata (short, clear orig_text vs correct_text)
    errata = json.loads((ietf_dir / "errata.json").read_text(encoding="utf-8"))
    good_errata: list[dict] = []
    errata_rfcs: set[int] = set()
    for er in errata:
        if er.get("errata_type_code") != "Technical":
            continue
        if er.get("errata_status_code") not in ("Verified", "Held for Document Update"):
            continue
        doc = str(er.get("doc-id", ""))
        if not doc.startswith("RFC"):
            continue
        num = int(doc[3:])
        rec = entries.get(str(num))
        if not rec or "STANDARD" not in rec["status"]:
            continue
        orig = (er.get("orig_text") or "").strip()
        corr = (er.get("correct_text") or "").strip()
        if not (40 <= len(orig) <= 700 and 40 <= len(corr) <= 700):
            continue
        if orig.lower() == corr.lower():
            continue
        # Avoid pure ASCII-art / diagram errata
        if orig.count("+---") > 0 or orig.count("|") > 4 or corr.count("+---") > 0:
            continue
        good_errata.append(er)
        if len(errata_rfcs) < 55:
            errata_rfcs.add(num)

    needed_rfcs: set[int] = set()
    for old_n, new_n in obs_pairs:
        needed_rfcs.add(old_n)
        needed_rfcs.add(new_n)
    needed_rfcs.update(errata_rfcs)

    # Save index metadata for selected RFCs & pairs
    (ietf_dir / "selected_metadata.json").write_text(
        json.dumps(
            {
                "obs_pairs": obs_pairs,
                "needed_rfcs": sorted(needed_rfcs),
                "entries": {str(n): entries[str(n)] for n in sorted(needed_rfcs) if str(n) in entries},
                "good_errata_count": len(good_errata),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Download missing RFC .txt files in parallel
    missing = [n for n in sorted(needed_rfcs) if not (txt_dir / f"rfc{n}.txt").exists()]
    print(f"[ietf] selected {len(needed_rfcs)} RFCs ({len(obs_pairs)} obsoletes pairs), downloading {len(missing)} .txt files...")

    def _dl_rfc(num: int) -> bool:
        url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
        try:
            r = client.get(url, timeout=25.0)
            if r.status_code == 200 and len(r.text) > 1000:
                (txt_dir / f"rfc{num}.txt").write_text(r.text, encoding="utf-8")
                return True
        except Exception:
            pass
        return False

    ok = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_dl_rfc, missing):
            if res:
                ok += 1
    total_present = len(list(txt_dir.glob("rfc*.txt")))
    print(f"[ietf] downloaded {ok}/{len(missing)} new RFCs (total cached: {total_present})")


def fetch_matched_wikipedia(client: httpx.Client) -> None:
    """Fetch real Wikipedia articles & historical revisions matched to IBM WikiContradict topics."""
    out_dir = RAW_DIR / "wikipedia_matched"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "wiki_articles_and_revs.json"
    if out_file.exists() and out_file.stat().st_size > 50_000:
        data = json.loads(out_file.read_text(encoding="utf-8"))
        print(f"[wiki] already cached {len(data)} Wikipedia articles")
        return

    wc = json.loads(Path("data/external/wikicontradict.json").read_text(encoding="utf-8"))
    # Collect unique Wikipedia titles from WikiContradict plus diverse encyclopedic topics with clear temporal/regional facts
    wc_titles = sorted({str(x.get("WikipediaArticleTitle", "")).strip() for x in wc if x.get("WikipediaArticleTitle")})
    extra_titles = [
        "European Union", "United States", "Minimum wage", "Speed limit", "Drinking age",
        "Driving age", "Capital punishment", "Daylight saving time", "Metric system",
        "Copyright term", "Value-added tax", "Corporate tax", "Income tax", "Parental leave",
        "Annual leave", "Retirement age", "Health care", "Passport", "Visa policy",
        "Python (programming language)", "Linux kernel", "HTTP", "Transport Layer Security",
        "Bitcoin", "Ethereum", "SpaceX", "International Space Station", "James Webb Space Telescope",
        "World Health Organization", "United Nations", "NATO", "BRICS", "Eurozone",
        "Apple Inc.", "Microsoft", "Google", "Amazon (company)", "NVIDIA", "Tesla, Inc.",
        "OpenAI", "Anthropic", "Meta Platforms", "Netflix", "Spotify",
        "Mount Everest", "Burj Khalifa", "Tokyo", "London", "New York City", "Singapore",
        "India", "Germany", "Japan", "Brazil", "Australia", "Canada", "Switzerland",
    ]
    # Keep ~80 non-WikiContradict articles (so cal/dev/test are strictly document-disjoint from WikiContradict!)
    titles_to_fetch = [t for t in extra_titles if t not in set(wc_titles)] + wc_titles[:25]

    api_url = "https://en.wikipedia.org/w/api.php"
    results: list[dict] = []

    def _fetch_title(title: str) -> dict | None:
        try:
            # 1. Current plain-text extract + latest revid
            r1 = client.get(
                api_url,
                params={
                    "action": "query",
                    "prop": "extracts|revisions|info",
                    "titles": title,
                    "explaintext": 1,
                    "exchars": 8000,
                    "rvprop": "ids|timestamp",
                    "rvlimit": 1,
                    "inprop": "url",
                    "format": "json",
                    "redirects": 1,
                },
                timeout=20.0,
            )
            if r1.status_code != 200:
                return None
            pages = r1.json().get("query", {}).get("pages", {})
            page = next(iter(pages.values()), None)
            if not page or "missing" in page:
                return None
            extract = (page.get("extract") or "").strip()
            if len(extract) < 500:
                return None
            revs = page.get("revisions", [])
            curr_rev = revs[0] if revs else {}

            # 2. Fetch an older revision (~2018-01-01) for real historical supersession comparisons
            r2 = client.get(
                api_url,
                params={
                    "action": "query",
                    "prop": "revisions",
                    "titles": page["title"],
                    "rvstart": "2018-06-01T00:00:00Z",
                    "rvdir": "older",
                    "rvlimit": 1,
                    "rvprop": "ids|timestamp|content",
                    "rvslots": "main",
                    "format": "json",
                },
                timeout=20.0,
            )
            old_rev_id = None
            old_ts = None
            old_wikitext = ""
            if r2.status_code == 200:
                p2 = next(iter(r2.json().get("query", {}).get("pages", {}).values()), {})
                revs2 = p2.get("revisions", [])
                if revs2:
                    old_rev_id = revs2[0].get("revid")
                    old_ts = revs2[0].get("timestamp", "")[:10]
                    slots = revs2[0].get("slots", {}).get("main", {})
                    raw_wt = slots.get("*", "") or slots.get("content", "")
                    # Clean basic wikitext markup from lead section
                    lead = raw_wt.split("\n==")[0][:4500]
                    lead = re.sub(r"\{\{[^\{\}]*\}\}", "", lead)
                    lead = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", lead)
                    lead = re.sub(r"<ref[^>]*>.*?</ref>", "", lead, flags=re.DOTALL)
                    lead = re.sub(r"<[^>]+>", "", lead)
                    lead = re.sub(r"'{2,}", "", lead)
                    old_wikitext = re.sub(r"\n{3,}", "\n\n", lead).strip()

            return {
                "title": page["title"],
                "url": page.get("fullurl", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}"),
                "in_wikicontradict": title in set(wc_titles),
                "current_revid": curr_rev.get("revid"),
                "current_date": (curr_rev.get("timestamp") or "")[:10],
                "current_text": extract,
                "old_revid": old_rev_id,
                "old_date": old_ts,
                "old_lead_text": old_wikitext[:3000],
            }
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_title, titles_to_fetch):
            if res:
                results.append(res)

    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with_old = sum(1 for x in results if len(x.get("old_lead_text", "")) > 300)
    print(f"[wiki] fetched {len(results)} Wikipedia articles ({with_old} with 2018 historical revision)")


def main() -> None:
    with httpx.Client(headers=HEADERS, follow_redirects=True) as client:
        fetch_eu_gdpr(client)
        fetch_gitlab_policies_and_history(client)
        fetch_selected_ietf_rfcs(client)
        fetch_matched_wikipedia(client)
    print("Detailed real-world source fetch complete.")


if __name__ == "__main__":
    main()
