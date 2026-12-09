"""OpenAlex client: citation counts for publications identified by PMID."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from clinical_trials.ingest.http import get_json_with_retry

BASE_URL = "https://api.openalex.org/works"
MAILTO = "clinical-trials-analytics@users.noreply.github.com"
USER_AGENT = f"clinical-trials-analytics/0.1 (mailto:{MAILTO})"
SELECT = "id,ids,publication_year,cited_by_count,type"
COLUMNS = ["pmid", "openalex_id", "publication_year", "cited_by_count", "work_type"]
BATCH = 100
LONG_WAIT = 120  # a Retry-After above this many seconds means the daily budget is gone


class OpenAlexBudgetExhausted(Exception):
    """OpenAlex refused further requests until the budget resets."""

    def __init__(self, reset_seconds: int | None = None):
        self.reset_seconds = reset_seconds
        super().__init__(f"OpenAlex budget exhausted; resets in {reset_seconds}s")


def _retry_seconds(resp) -> float | None:
    headers = getattr(resp, "headers", None) or {}
    for name in ("Retry-After", "X-RateLimit-Reset"):
        value = headers.get(name)
        try:
            if value is not None:
                return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _on_429(resp) -> float | None:
    wait = _retry_seconds(resp)
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001 - body is optional
        body = {}
    text = json.dumps(body) if isinstance(body, dict) else ""
    if (wait is not None and wait > LONG_WAIT) or "Insufficient budget" in text:
        raise OpenAlexBudgetExhausted(int(wait) if wait is not None else None)
    return wait


def _pmid_digits(ids: dict) -> str | None:
    url = (ids or {}).get("pmid")
    return url.rstrip("/").rsplit("/", 1)[-1] if url else None


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["pmid"] = df["pmid"].astype("object")
    for col in ("openalex_id", "work_type"):
        df[col] = df[col].astype("object")
    for col in ("publication_year", "cited_by_count"):
        df[col] = pd.to_numeric(df[col]).astype("Int64")
    return df


def _request_batch(chunk: list[str], session) -> list[dict]:
    params = {
        "filter": "pmid:" + "|".join(chunk),
        "select": SELECT,
        "per-page": 200,
        "mailto": MAILTO,
    }
    api_key = os.environ.get("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key
    body = get_json_with_retry(
        session, BASE_URL, params, {"User-Agent": USER_AGENT}, on_429=_on_429
    )
    rows = []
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
    return rows


def fetch_works(pmids: list[str], *, session=None, batch: int = BATCH) -> pd.DataFrame:
    """Return one row per PMID found in OpenAlex; PMIDs OpenAlex does not know are absent."""
    unique = list(dict.fromkeys(str(p) for p in pmids if p))
    session = session or requests.Session()
    rows: list[dict] = []
    for start in range(0, len(unique), batch):
        rows.extend(_request_batch(unique[start : start + batch], session))
    return _frame(rows)


def _load_cache(cache_dir: Path) -> tuple[set[str], list[dict]]:
    requested: set[str] = set()
    rows: list[dict] = []
    for f in sorted(cache_dir.glob("batch_*.json")):
        data = json.loads(f.read_text())
        requested.update(data["requested"])
        rows.extend(data["works"])
    return requested, rows


def _write_batch(cache_dir: Path, chunk: list[str], rows: list[dict]) -> None:
    digest = hashlib.sha1("|".join(chunk).encode()).hexdigest()[:16]
    final = cache_dir / f"batch_{digest}.json"
    tmp = cache_dir / f".{final.name}.tmp"
    tmp.write_text(json.dumps({"requested": chunk, "works": rows}))
    os.replace(tmp, final)


def _report(requested: int, resolved: int, remaining: int, reset: int | None) -> None:
    msg = f"openalex coverage: requested={requested} resolved={resolved} remaining={remaining}"
    if remaining and reset is not None:
        at = datetime.now(UTC) + timedelta(seconds=reset)
        msg += f" (budget exhausted; resets in {reset}s, ~{at:%Y-%m-%d %H:%M} UTC)"
    elif remaining:
        msg += " (budget exhausted)"
    print(msg, file=sys.stderr)


def fetch_works_cached(
    pmids: list[str], cache_dir: Path, *, session=None, batch: int = BATCH
) -> pd.DataFrame:
    """Like fetch_works, but resumable: finished batches persist in `cache_dir`.

    PMIDs OpenAlex returned nothing for are remembered too. On budget exhaustion the
    function stops and returns the works cached so far; coverage goes to stderr.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(str(p) for p in pmids if p))
    wanted = set(unique)
    done, cached_rows = _load_cache(cache_dir)
    todo = [p for p in unique if p not in done]
    session = session or requests.Session()
    reset: int | None = None
    exhausted = False
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        try:
            rows = _request_batch(chunk, session)
        except OpenAlexBudgetExhausted as exc:
            exhausted, reset = True, exc.reset_seconds
            break
        _write_batch(cache_dir, chunk, rows)
        done.update(chunk)
        cached_rows.extend(rows)
    seen: set[str] = set()
    out = []
    for r in cached_rows:
        if r["pmid"] in wanted and r["pmid"] not in seen:
            seen.add(r["pmid"])
            out.append(r)
    remaining = len(wanted - done)
    if exhausted or remaining:
        _report(len(wanted), len(wanted & done), remaining, reset)
    else:
        _report(len(wanted), len(wanted & done), 0, None)
    return _frame(out)
