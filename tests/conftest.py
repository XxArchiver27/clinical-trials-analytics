"""Shared fixtures.

Tests marked `postgres` reload the `raw` schema (`ingest.run --mode fixtures`), so they must
never run against the real local database that holds the full registry snapshot and the dbt
marts. Locally (`PG_DSN` not set) the session therefore redirects `PG_DSN` to a separate
database, `clinical_trials_test`, on the same pgserver instance; it is created on demand and
the environment is restored afterwards. In CI `PG_DSN` is set and points at a disposable
service container, so it is left unchanged.

Everything resolves the DSN through `config.pg_dsn()` at call time, so the redirect applies.
"""

from __future__ import annotations

import os
from urllib.parse import quote, urlparse, urlunparse

import psycopg
import pytest

TEST_DB = "clinical_trials_test"


def derive_test_dsn(dsn: str, dbname: str = TEST_DB) -> str:
    """The same server as `dsn` (socket or TCP), but database `dbname`."""
    u = urlparse(dsn)
    return urlunparse(u._replace(path="/" + quote(dbname)))


def _ensure_database(dsn: str, dbname: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", [dbname]).fetchone()
        if not exists:
            conn.execute(f'CREATE DATABASE "{dbname}"')


@pytest.fixture(scope="session", autouse=True)
def pg_test_redirect(request):
    """Point `postgres`-marked tests at `clinical_trials_test` unless PG_DSN is preset.

    Yields True when redirected (local run), False when the environment's PG_DSN is kept.
    """
    if os.environ.get("PG_DSN") or not any(
        item.get_closest_marker("postgres") for item in request.session.items
    ):
        yield False
        return
    from clinical_trials import config

    main_dsn = config.pg_dsn()  # PG_DSN is unset: the local pgserver
    _ensure_database(main_dsn, TEST_DB)
    os.environ["PG_DSN"] = derive_test_dsn(main_dsn)
    try:
        yield True
    finally:
        del os.environ["PG_DSN"]
