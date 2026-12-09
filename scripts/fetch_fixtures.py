"""Fetch a ~300-study sample of ClinicalTrials.gov into data/fixtures/ctgov_sample.jsonl.gz.

Run outside the sandbox (needs network): `uv run python scripts/fetch_fixtures.py`.
"""

from __future__ import annotations

import gzip
import json
import sys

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

    def status_of(s: dict) -> str:
        return s["protocolSection"]["statusModule"]["overallStatus"]

    by_status = {st: count(seen, lambda s, st=st: status_of(s) == st) for st in STATUSES}
    n_results = count(seen, has_results)
    n_pmids = count(seen, has_result_pmid)
    problems = []
    if n_results < MIN_WITH_RESULTS:
        problems.append(f"with results {n_results} < {MIN_WITH_RESULTS}")
    if n_pmids < MIN_WITH_RESULT_PMIDS:
        problems.append(f"with RESULT PMIDs {n_pmids} < {MIN_WITH_RESULT_PMIDS}")
    problems += [f"{st} {n} < {PER_STATUS}" for st, n in by_status.items() if n < PER_STATUS]
    if problems:
        sys.exit(
            "Fixture sample is too thin, nothing written: "
            + "; ".join(problems)
            + f" (total {len(seen)})"
        )

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as fh:
        for study in seen.values():
            fh.write(json.dumps(study, ensure_ascii=False) + "\n")
    print(f"studies: {len(seen)}")
    print(f"with results: {count(seen, has_results)}")
    print(f"with RESULT PMIDs: {count(seen, has_result_pmid)}")
    for status, n in by_status.items():
        print(f"{status}: {n}")


if __name__ == "__main__":
    main()
