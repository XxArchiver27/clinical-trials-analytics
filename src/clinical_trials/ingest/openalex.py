"""OpenAlex client: citation counts for publications identified by PMID."""

from __future__ import annotations

import pandas as pd
import requests

from clinical_trials.ingest.http import get_json_with_retry

BASE_URL = "https://api.openalex.org/works"
MAILTO = "clinical-trials-analytics@users.noreply.github.com"
USER_AGENT = f"clinical-trials-analytics/0.1 (mailto:{MAILTO})"
SELECT = "id,ids,publication_year,cited_by_count,type"
COLUMNS = ["pmid", "openalex_id", "publication_year", "cited_by_count", "work_type"]


def _pmid_digits(ids: dict) -> str | None:
    url = (ids or {}).get("pmid")
    return url.rstrip("/").rsplit("/", 1)[-1] if url else None


def fetch_works(pmids: list[str], *, session=None, batch: int = 50) -> pd.DataFrame:
    """Return one row per PMID found in OpenAlex; PMIDs OpenAlex does not know are absent."""
    unique = list(dict.fromkeys(p for p in pmids if p))
    session = session or requests.Session()
    rows: list[dict] = []
    for start in range(0, len(unique), batch):
        chunk = unique[start : start + batch]
        params = {
            "filter": "pmid:" + "|".join(chunk),
            "select": SELECT,
            "per-page": 200,
            "mailto": MAILTO,
        }
        body = get_json_with_retry(session, BASE_URL, params, {"User-Agent": USER_AGENT})
        for item in body.get("results", []):
            pmid = _pmid_digits(item.get("ids"))
            if pmid is None:
                continue
            rows.append(
                {
                    "pmid": pmid,
                    "openalex_id": item["id"].rsplit("/", 1)[-1],
                    "publication_year": item.get("publication_year"),
                    "cited_by_count": item.get("cited_by_count"),
                    "work_type": item.get("type"),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)
