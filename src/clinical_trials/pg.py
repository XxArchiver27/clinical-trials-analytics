"""Local PostgreSQL (pgserver) and helpers to expose its DSN to other tools."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from clinical_trials.config import project_path


def local_server() -> str:
    """Start (or reuse) a pgserver instance (data/pgdata, see `_pgdata_dir`) and return its DSN.

    The server is left running after the process exits, so `make dbt` and the notebooks
    can reach it; it is a no-op to call this again.
    """
    import pgserver

    pgdata = _pgdata_dir()
    pgdata.mkdir(parents=True, exist_ok=True)
    return pgserver.get_server(pgdata, cleanup_mode=None).get_uri()


def _pgdata_dir() -> Path:
    """data/pgdata, unless the repo path contains spaces.

    pgserver passes the (symlink-resolved) data directory unquoted to postgres (`-k <dir>`),
    so such a path cannot work; fall back to a space-free directory under the user's home.
    """
    pgdata = project_path("data", "pgdata")
    if " " not in str(pgdata):
        return pgdata
    return Path.home() / ".local" / "share" / "clinical-trials-analytics" / "pgdata"


def dsn_to_env(dsn: str) -> dict[str, str]:
    """Split a postgresql:// DSN into libpq PG* variables (host may be a socket directory)."""
    u = urlparse(dsn)
    query = parse_qs(u.query)
    host = query.get("host", [u.hostname or ""])[0]
    return {
        "PGHOST": unquote(host),
        "PGPORT": str(u.port or query.get("port", ["5432"])[0]),
        "PGUSER": unquote(u.username or ""),
        "PGPASSWORD": unquote(u.password or ""),
        "PGDATABASE": unquote(u.path.lstrip("/")) or "postgres",
    }


def env_exports(dsn: str) -> str:
    """Shell `export` lines for `eval`."""
    return "\n".join(f"export {k}={shlex.quote(v)}" for k, v in dsn_to_env(dsn).items())


if __name__ == "__main__":
    from clinical_trials.config import pg_dsn

    if "--env" not in sys.argv[1:]:
        sys.exit("usage: python -m clinical_trials.pg --env")
    print(env_exports(pg_dsn()))
