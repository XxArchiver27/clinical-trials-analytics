"""Fetch a ~300-study sample of ClinicalTrials.gov into data/fixtures/ctgov_sample.jsonl.gz.

Run outside the sandbox (needs network): `uv run python scripts/fetch_fixtures.py`.
"""

from __future__ import annotations

import gzip
import json

import requests

from clinical_trials.config import FIXTURES_DIR
from clinical_trials.ingest import ctgov

STATUSES = ["COMPLETED", "TERMINATED", "WITHDRAWN"]
PER_STATUS = 100
MIN_WITH_RESULTS = 20
MIN_WITH_RESULT_PMIDS = 20
OUT = FIXTURES_DIR / "ctgov_sample.jsonl.gz"


def has_results(study: dict) -> bool:
    return bool(study.get("hasResults"))


def has_result_pmid(study: dict) -> bool:
    refs = study.get("protocolSection", {}).get("referencesModule", {}).get("references", [])
    return any(r.get("type") == "RESULT" and r.get("pmid") for r in refs)


def take(session, params: dict, limit: int, seen: dict, predicate=None) -> None:
    """Add up to `limit` new studies matching `predicate` (default: any) to `seen`."""
    added = 0
    for studies, _ in ctgov.iter_pages(session, page_size=100, extra_params=params):
        for study in studies:
            nct = study["protocolSection"]["identificationModule"]["nctId"]
            if nct in seen or (predicate and not predicate(study)):
                continue
            seen[nct] = study
            added += 1
            if added >= limit:
                return


def count(seen: dict, predicate) -> int:
    return sum(1 for s in seen.values() if predicate(s))


def main() -> None:
    session = requests.Session()
    seen: dict[str, dict] = {}
    for status in STATUSES:
        take(session, {"filter.overallStatus": status}, PER_STATUS, seen)
    # Top up the two rarer kinds; the rare filters run over all statuses of interest.
    status_filter = {"filter.overallStatus": "|".join(STATUSES)}
    missing = MIN_WITH_RESULTS - count(seen, has_results)
    if missing > 0:
        take(
            session,
            {**status_filter, "filter.advanced": "AREA[HasResults]true"},
            missing,
            seen,
            has_results,
        )
    missing = MIN_WITH_RESULT_PMIDS - count(seen, has_result_pmid)
    if missing > 0:
        take(
            session,
            {**status_filter, "filter.advanced": "AREA[ReferenceType]RESULT"},
            missing,
            seen,
            has_result_pmid,
        )

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as fh:
        for study in seen.values():
            fh.write(json.dumps(study, ensure_ascii=False) + "\n")
    print(f"studies: {len(seen)}")
    print(f"with results: {count(seen, has_results)}")
    print(f"with RESULT PMIDs: {count(seen, has_result_pmid)}")
    for status in STATUSES:
        n = count(
            seen, lambda s, st=status: s["protocolSection"]["statusModule"]["overallStatus"] == st
        )
        print(f"{status}: {n}")


if __name__ == "__main__":
    main()
