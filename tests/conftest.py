"""Shared fixtures.

Tests marked `postgres` reload the `raw` schema (`ingest.run --mode fixtures`), so they must
never run against the real local database that holds the full registry snapshot and the dbt
marts. The session fixture `pg_test_redirect` therefore enforces:

- `PG_DSN` unset (local pgserver): redirect `PG_DSN` to database `clinical_trials_test` on the
  same server (created on demand) for the session, then unset it again.
- `PG_DSN` set and `CI` set: kept unchanged; CI's database is a disposable service container.
- `PG_DSN` set, `CI` unset: allowed only if it already names `clinical_trials_test`; otherwise
  the run is aborted before anything touches the database.

Everything resolves the DSN through `config.pg_dsn()` at call time, so the redirect applies.
"""

from __future__ import annotations

import os

import psycopg
import pytest
from dbtest import TEST_DB, derive_test_dsn, dsn_dbname
from psycopg import sql


def _ensure_database(dsn: str, dbname: str) -> None:
    with psycopg.connect(dsn, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", [dbname]).fetchone()
        if exists:
            return
        try:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(dbname)))
        except psycopg.errors.DuplicateDatabase:  # created concurrently (e.g. pytest-xdist)
            pass


@pytest.fixture(scope="session", autouse=True)
def pg_test_redirect(request):
    """Yield True when redirected to the test database, False otherwise."""
    if not any(item.get_closest_marker("postgres") for item in request.session.items):
        yield False
        return
    preset = os.environ.get("PG_DSN")
    if preset:
        if not os.environ.get("CI") and dsn_dbname(preset) != TEST_DB:
            pytest.exit(
                f"PG_DSN points at database {dsn_dbname(preset)!r}, not {TEST_DB!r}; refusing to "
                "run postgres tests against it (they reload raw.*). Unset PG_DSN to use the "
                "isolated local test database.",
                returncode=2,
            )
        yield False
        return
    from clinical_trials import config

    main_dsn = config.pg_dsn()  # PG_DSN is unset: the local pgserver
    _ensure_database(main_dsn, TEST_DB)
    os.environ["PG_DSN"] = derive_test_dsn(main_dsn)
    try:
        yield True
    finally:
        # PG_DSN was unset before this fixture (the other branches returned), so restoring
        # the original environment means removing it again.
        os.environ.pop("PG_DSN", None)
