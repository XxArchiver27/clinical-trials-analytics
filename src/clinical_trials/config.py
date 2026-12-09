"""Project paths and settings."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Date of the registry snapshot the analysis is pinned to (ISO, overridable via env).
SNAPSHOT_DATE: str = os.environ.get("SNAPSHOT_DATE", "2026-12-09")


def project_path(*parts: str) -> Path:
    """Path inside the repository."""
    return PROJECT_ROOT.joinpath(*parts)


RAW_DIR = project_path("data", "raw")
PARQUET_DIR = project_path("data", "parquet")
FIXTURES_DIR = project_path("data", "fixtures")


def pg_dsn() -> str:
    """PostgreSQL DSN: `PG_DSN` from the environment, else a local pgserver instance."""
    dsn = os.environ.get("PG_DSN")
    if dsn:
        return dsn
    from clinical_trials import pg  # imported lazily: pgserver is only needed without PG_DSN

    return pg.local_server()
