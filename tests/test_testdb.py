"""Guard: local postgres tests must not touch the real database."""

from __future__ import annotations

from urllib.parse import unquote, urlparse

import pytest
from conftest import TEST_DB, derive_test_dsn

from clinical_trials import config


def test_derive_test_dsn_socket_and_tcp():
    sock = "postgresql://postgres:@/postgres?host=/tmp/pg%20dir"
    assert derive_test_dsn(sock) == f"postgresql://postgres:@/{TEST_DB}?host=/tmp/pg%20dir"
    tcp = "postgresql://u:p@db:5433/trials"
    assert derive_test_dsn(tcp) == f"postgresql://u:p@db:5433/{TEST_DB}"


@pytest.mark.postgres
def test_local_postgres_tests_use_isolated_database(pg_test_redirect):
    if not pg_test_redirect:
        pytest.skip("PG_DSN provided by the environment (CI)")
    assert unquote(urlparse(config.pg_dsn()).path.lstrip("/")) == TEST_DB
