"""ClinicalTrials.gov API v2 client: paginated fetch and resumable snapshot download."""

from __future__ import annotations

import gzip
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

import requests

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
USER_AGENT = "clinical-trials-analytics/0.1"
MAX_RETRIES = 6
STATE_FILE = "_state.json"

# Module names per the spec (section 3.1). Re-check against /api/v2/studies/metadata
# on the first live run.
FIELDS: list[str] = [
    "IdentificationModule",
    "StatusModule",
    "SponsorCollaboratorsModule",
    "DesignModule",
    "ArmsInterventionsModule",
    "ConditionsModule",
    "ConditionBrowseModule",
    "ContactsLocationsModule",
    "ReferencesModule",
    "HasResults",
]


def _get_with_retry(session, params: dict) -> dict:
    """GET one page, retrying 429/5xx/connection errors/timeouts with a 2**attempt second pause."""
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = session.get(BASE_URL, params=params, headers=headers, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_RETRIES:
                raise
        else:
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
            if attempt == MAX_RETRIES:
                resp.raise_for_status()
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def iter_pages(
    session,
    *,
    page_size: int = 1000,
    since: str | None = None,
    start_token: str | None = None,
    extra_params: dict | None = None,
) -> Iterator[tuple[list[dict], str | None]]:
    """Yield (studies of the page, next page token); the last page has token None.

    `extra_params` are merged into the query; a `filter.advanced` there is AND-ed
    with the `since` filter.
    """
    params: dict = {
        "format": "json",
        "pageSize": page_size,
        "fields": ",".join(FIELDS),
        **(extra_params or {}),
    }
    if since:
        advanced = f"AREA[LastUpdatePostDate]RANGE[{since},MAX]"
        if params.get("filter.advanced"):
            advanced = f"({params['filter.advanced']}) AND {advanced}"
        params["filter.advanced"] = advanced
    token = start_token
    if token is None:
        params["countTotal"] = "true"  # only on the very first request
    while True:
        if token:
            params["pageToken"] = token
        body = _get_with_retry(session, params)
        token = body.get("nextPageToken")
        yield body.get("studies", []), token
        if not token:
            return
        params.pop("countTotal", None)


def _read_state(out_dir: Path) -> dict:
    path = out_dir / STATE_FILE
    if path.exists():
        return json.loads(path.read_text())
    return {"next_token": None, "pages": 0, "studies": 0}


def download_snapshot(out_dir: Path, *, since: str | None = None, session=None) -> int:
    """Write `page_NNNNN.jsonl.gz` files (one study per line) into out_dir.

    Progress is kept in `_state.json`, so a rerun resumes after the last finished page.
    Returns the total number of studies stored.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    state = _read_state(out_dir)
    if state["pages"] and state.get("since") != since:
        raise ValueError(
            f"{out_dir} holds a download started with since={state.get('since')!r}; "
            f"refusing to resume it with since={since!r}. Use another directory or delete it."
        )
    state["since"] = since
    if state["pages"] and state["next_token"] is None:  # finished earlier
        return state["studies"]
    session = session or requests.Session()
    for studies, token in iter_pages(
        session, since=since, start_token=state["next_token"] if state["pages"] else None
    ):
        state["pages"] += 1
        state["studies"] += len(studies)
        with gzip.open(out_dir / f"page_{state['pages']:05d}.jsonl.gz", "wt") as fh:
            for study in studies:
                fh.write(json.dumps(study, ensure_ascii=False) + "\n")
        state["next_token"] = token
        tmp = out_dir / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, out_dir / STATE_FILE)  # atomic: a crash never leaves a torn state
    return state["studies"]
