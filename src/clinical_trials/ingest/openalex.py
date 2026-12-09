"""OpenAlex client: citation counts for publications identified by PMID."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from clinical_trials import config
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


class OpenAlexRequestError(requests.HTTPError):
    """A request failed after retries; the message never contains the API key."""


ENV_FILE = config.PROJECT_ROOT / ".env"
_KEY_IN_URL = re.compile(r"(api_key=)[^&\s'\"]+")


def _api_key() -> str | None:
    """OPENALEX_API_KEY from the environment, else from the project's .env file."""
    key = os.environ.get("OPENALEX_API_KEY")
    if key:
        return key
    try:
        lines = ENV_FILE.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, sep, value = line.partition("=")
        if sep and name.strip() == "OPENALEX_API_KEY":
            value = value.strip().strip("'\"")
            return value or None
    return None


def _scrub(text: str, key: str | None) -> str:
    if key:
        text = text.replace(key, "***")
    return _KEY_IN_URL.sub(r"\1***", text)


def _header_seconds(resp, name: str) -> float | None:
    value = (getattr(resp, "headers", None) or {}).get(name)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _on_429(resp) -> float | None:
    """Raise OpenAlexBudgetExhausted for a spent budget, else return the Retry-After pause."""
    retry_after = _header_seconds(resp, "Retry-After")
    try:
        body = resp.json()
    except Exception:  # noqa: BLE001 - body is optional
        body = {}
    insufficient = "Insufficient budget" in (json.dumps(body) if isinstance(body, dict) else "")
    if insufficient or (retry_after is not None and retry_after > LONG_WAIT):
        reset = retry_after
        if reset is None:
            alt = _header_seconds(resp, "X-RateLimit-Reset")
            reset = alt if alt is not None and alt < 86400 else None
        raise OpenAlexBudgetExhausted(int(reset) if reset is not None else None)
    return retry_after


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
    api_key = _api_key()
    if api_key:
        params["api_key"] = api_key
    failure = None
    try:
        body = get_json_with_retry(
            session, BASE_URL, params, {"User-Agent": USER_AGENT}, on_429=_on_429
        )
    except requests.RequestException as exc:
        failure = _scrub(f"{type(exc).__name__}: {exc}", api_key)
    if failure is not None:  # raised outside the except block: no chained original
        raise OpenAlexRequestError(failure)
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
        try:
            data = json.loads(f.read_text())
            batch_requested, batch_works = list(data["requested"]), list(data["works"])
        except (OSError, ValueError, KeyError, TypeError):
            print(f"openalex cache: skipping unreadable {f.name}", file=sys.stderr)
            continue
        requested.update(batch_requested)
        rows.extend(batch_works)
    return requested, rows


def _write_batch(cache_dir: Path, chunk: list[str], rows: list[dict]) -> None:
    digest = hashlib.sha1("|".join(chunk).encode()).hexdigest()[:16]
    final = cache_dir / f"batch_{digest}.json"
    tmp = cache_dir / f".{final.name}.tmp"
    tmp.write_text(json.dumps({"requested": chunk, "works": rows}))
    os.replace(tmp, final)


def _report(
    requested: int, resolved: int, remaining: int, reset: int | None, error: str | None = None
) -> None:
    msg = f"openalex coverage: requested={requested} resolved={resolved} remaining={remaining}"
    if error:
        msg += f" (stopped on request error: {error})"
    elif remaining and reset is not None:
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
    error: str | None = None
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        try:
            rows = _request_batch(chunk, session)
        except OpenAlexBudgetExhausted as exc:
            exhausted, reset = True, exc.reset_seconds
            break
        except OpenAlexRequestError as exc:
            error = str(exc)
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
    _report(len(wanted), len(wanted & done), remaining, reset if exhausted else None, error)
    return _frame(out)
