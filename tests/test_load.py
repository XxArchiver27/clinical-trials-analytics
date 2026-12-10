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


def _jsonl(path, studies):
    import gzip
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as fh:
        fh.writelines(json.dumps(s) + "\n" for s in studies)


@pytest.mark.postgres
def test_increment_merges_by_nct_id(tmp_path):
    import copy
    import gzip
    import json

    from clinical_trials.ingest import flatten, load

    dsn = config.pg_dsn()
    run.main(["--mode", "fixtures"])  # full load: replace semantics
    assert load.raw_has_studies(dsn)
    before = _counts(dsn)

    with gzip.open(config.FIXTURES_DIR / "ctgov_sample.jsonl.gz", "rt") as fh:
        studies = [json.loads(x) for x in fh]
    changed = next(
        s
        for s in studies
        if len(s["protocolSection"].get("conditionsModule", {}).get("conditions", [])) >= 1
    )
    changed_id = changed["protocolSection"]["identificationModule"]["nctId"]
    changed = copy.deepcopy(changed)
    changed["protocolSection"]["identificationModule"]["briefTitle"] = "CHANGED TITLE"
    changed["protocolSection"]["conditionsModule"]["conditions"] = ["Only Condition"]
    new = copy.deepcopy(next(s for s in studies if s is not changed))
    new["protocolSection"]["identificationModule"]["nctId"] = "NCT99999999"
    _jsonl(tmp_path / "raw" / "page_00001.jsonl.gz", [changed, new])
    flatten.flatten(tmp_path / "raw", tmp_path / "parquet")

    counts = load.load_raw(tmp_path / "parquet", dsn, merge=True)

    after = _counts(dsn)
    assert after["studies"] == before["studies"] + 1 == counts["studies"]
    assert after["openalex_works"] == before["openalex_works"]  # no works in the increment
    assert not any(t.startswith("_stg_") for t in after)
    with psycopg.connect(dsn) as conn:
        title = conn.execute(
            "SELECT brief_title FROM raw.studies WHERE nct_id = %s", [changed_id]
        ).fetchone()[0]
        conds = conn.execute(
            "SELECT array_agg(condition) FROM raw.conditions WHERE nct_id = %s", [changed_id]
        ).fetchone()[0]
        untouched = conn.execute(
            "SELECT count(*) FROM raw.studies WHERE brief_title = 'CHANGED TITLE'"
        ).fetchone()[0]
        n_new = conn.execute(
            "SELECT count(*) FROM raw.studies WHERE nct_id = 'NCT99999999'"
        ).fetchone()[0]
    assert title == "CHANGED TITLE"
    assert conds == ["Only Condition"]  # replaced, not appended
    assert untouched == 1  # every other study keeps its row
    assert n_new == 1

    load.load_raw(tmp_path / "parquet", dsn, merge=True)  # an increment is idempotent
    assert _counts(dsn) == after


@pytest.mark.postgres
def test_merge_creates_missing_tables(tmp_path):
    import psycopg

    from clinical_trials.ingest import flatten, load

    dsn = config.pg_dsn()
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS raw CASCADE")
    assert not load.raw_has_studies(dsn)
    flatten.flatten(config.FIXTURES_DIR, tmp_path)
    counts = load.load_raw(tmp_path, dsn, merge=True)
    assert counts["studies"] > 0
    assert _counts(dsn)["studies"] == counts["studies"]
