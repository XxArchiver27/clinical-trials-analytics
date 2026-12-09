"""Raw-layer load tests. The `postgres` ones use PG_DSN or a local pgserver instance."""

from __future__ import annotations

from decimal import Decimal

import psycopg
import pytest

from clinical_trials import analysis, config, pg
from clinical_trials.ingest import run

RAW_TABLES = {
    "studies",
    "conditions",
    "condition_mesh",
    "interventions",
    "locations",
    "references",
    "openalex_works",
}


def test_dsn_to_env_tcp():
    env = pg.dsn_to_env("postgresql://alice:s3cret@db.example.org:5433/trials")
    assert env == {
        "PGHOST": "db.example.org",
        "PGPORT": "5433",
        "PGUSER": "alice",
        "PGPASSWORD": "s3cret",
        "PGDATABASE": "trials",
    }


def test_dsn_to_env_unix_socket():
    env = pg.dsn_to_env("postgresql://postgres:@/postgres?host=/tmp/pg%20dir")
    assert env["PGHOST"] == "/tmp/pg dir"
    assert env["PGUSER"] == "postgres"
    assert env["PGPASSWORD"] == ""
    assert env["PGDATABASE"] == "postgres"
    assert env["PGPORT"] == "5432"


def test_env_lines_are_shell_safe():
    lines = pg.env_exports("postgresql://u:p%20w@h/db")
    assert "export PGPASSWORD='p w'" in lines.splitlines()


def _counts(dsn: str) -> dict[str, int]:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'raw'")
        names = sorted(r[0] for r in cur.fetchall())
        out = {}
        for n in names:
            cur.execute(f'SELECT count(*) FROM raw."{n}"')
            out[n] = cur.fetchone()[0]
    return out


@pytest.mark.postgres
def test_load_fixtures_creates_raw_tables():
    summary = run.main(["--mode", "fixtures"])
    counts = _counts(config.pg_dsn())
    assert set(counts) >= RAW_TABLES
    assert counts["studies"] == summary["studies"] > 0
    assert counts["openalex_works"] == summary["openalex_works"] > 0


@pytest.mark.postgres
def test_load_is_idempotent():
    run.main(["--mode", "fixtures"])
    first = _counts(config.pg_dsn())
    run.main(["--mode", "fixtures"])
    assert _counts(config.pg_dsn()) == first


@pytest.mark.postgres
def test_q_binds_params_and_converts_decimal():
    df = analysis.q("SELECT %(n)s::int AS n, 1.5::numeric AS d", n=7)
    assert df.loc[0, "n"] == 7
    assert df["d"].dtype == float
    assert not isinstance(df.loc[0, "d"], Decimal)
