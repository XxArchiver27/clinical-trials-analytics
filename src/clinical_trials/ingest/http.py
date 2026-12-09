"""Shared HTTP helper: GET JSON with exponential-backoff retries."""

from __future__ import annotations

import time

import requests

MAX_RETRIES = 6


def get_json_with_retry(
    session,
    url: str,
    params: dict,
    headers: dict,
    *,
    max_retries: int = MAX_RETRIES,
    on_429=None,
) -> dict:
    """GET JSON, retrying 429/5xx/connection errors/timeouts with a 2**attempt second pause.

    Other 4xx responses raise immediately. 1 + max_retries attempts in total.
    `on_429(resp)` (optional) is called for every 429: it may raise to abort, or return the
    number of seconds to sleep instead of 2**attempt (None keeps the default).
    """
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == max_retries:
                raise
            pause = None
        else:
            pause = on_429(resp) if (resp.status_code == 429 and on_429) else None
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
            if attempt == max_retries:
                resp.raise_for_status()
        time.sleep(2**attempt if pause is None else pause)
    raise AssertionError("unreachable")
