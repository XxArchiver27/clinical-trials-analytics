"""Guard: local postgres tests must not touch the real database."""

from __future__ import annotations

import os

import pytest
from dbtest import TEST_DB, derive_test_dsn, dsn_dbname

from clinical_trials import config


def test_derive_test_dsn_socket_and_tcp():
    sock = "postgresql://postgres:@/postgres?host=/tmp/pg%20dir"
    assert derive_test_dsn(sock) == f"postgresql://postgres:@/{TEST_DB}?host=/tmp/pg%20dir"
    tcp = "postgresql://u:p@db:5433/trials"
    assert derive_test_dsn(tcp) == f"postgresql://u:p@db:5433/{TEST_DB}"


@pytest.mark.postgres
def test_postgres_tests_use_isolated_database(pg_test_redirect):
    if os.environ.get("CI"):
        pytest.skip("CI uses its own disposable database")
    assert dsn_dbname(config.pg_dsn()) == TEST_DB
