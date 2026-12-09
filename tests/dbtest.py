"""Helpers for the isolated test database (plain module, importable from tests and conftest)."""

from __future__ import annotations

from urllib.parse import quote, unquote, urlparse, urlunparse

TEST_DB = "clinical_trials_test"


def derive_test_dsn(dsn: str, dbname: str = TEST_DB) -> str:
    """The same server as `dsn` (socket or TCP), but database `dbname`."""
    u = urlparse(dsn)
    return urlunparse(u._replace(path="/" + quote(dbname)))


def dsn_dbname(dsn: str) -> str:
    """Database name of a postgresql:// DSN."""
    return unquote(urlparse(dsn).path.lstrip("/"))
