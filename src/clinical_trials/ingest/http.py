"""Shared HTTP helper: GET JSON with exponential-backoff retries."""

from __future__ import annotations

import time

import requests

MAX_RETRIES = 6


def get_json_with_retry(
    session, url: str, params: dict, headers: dict, *, max_retries: int = MAX_RETRIES
) -> dict:
    """GET JSON, retrying 429/5xx/connection errors/timeouts with a 2**attempt second pause.

    Other 4xx responses raise immediately. 1 + max_retries attempts in total.
    """
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=60)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == max_retries:
                raise
        else:
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
                return resp.json()
            if attempt == max_retries:
                resp.raise_for_status()
        time.sleep(2**attempt)
    raise AssertionError("unreachable")
