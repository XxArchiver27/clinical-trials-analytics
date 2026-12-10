"""Load Parquet files into the PostgreSQL `raw` schema through DuckDB's postgres extension."""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

from clinical_trials import config


def _q(name: str) -> str:
    """Quote an SQL identifier (e.g. `references` is reserved in PostgreSQL)."""
    return '"' + name.replace('"', '""') + '"'


def _table_exists(con, name: str) -> bool:
    try:
        con.execute(f"SELECT 1 FROM pg.raw.{_q(name)} LIMIT 0")
    except duckdb.CatalogException:
        return False
    return True


# Merge keys of the raw tables: everything is keyed by nct_id except the OpenAlex works.
MERGE_KEY = {"openalex_works": "pmid"}


def raw_has_studies(dsn: str) -> bool:
    """True if `raw.studies` exists and holds rows (i.e. an increment has something to merge into)."""
    import psycopg

    with psycopg.connect(dsn) as conn:
        if conn.execute("SELECT to_regclass('raw.studies')").fetchone()[0] is None:
            return False
        return conn.execute("SELECT EXISTS (SELECT 1 FROM raw.studies)").fetchone()[0]


def _merge_table(dsn: str, name: str) -> int:
    """Merge staging table raw._stg_<name> into raw.<name> in one transaction.

    Rows of `raw.<name>` whose key appears in the staged increment (studies' `nct_id`, works'
    `pmid`) are deleted, so a changed study loses its old child rows, then every staged row is
    inserted. A table that does not exist yet is created from the increment. Returns the count.
    """
    import psycopg

    key = MERGE_KEY.get(name, "nct_id")
    ids = _q("_stg_openalex_works" if key == "pmid" else "_stg_studies")
    t, stg = _q(name), _q(f"_stg_{name}")
    with psycopg.connect(dsn) as conn, conn.transaction():
        if conn.execute("SELECT to_regclass(%s)", [f"raw.{t}"]).fetchone()[0] is None:
            print(f"raw.{name} does not exist: full load instead of merge")
            conn.execute(f"CREATE TABLE raw.{t} AS SELECT * FROM raw.{stg}")
        else:
            cols = [
                r[0]
                for r in conn.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'raw' AND table_name = %s ORDER BY ordinal_position",
                    [f"_stg_{name}"],
                )
            ]
            col_list = ", ".join(_q(c) for c in cols)
            conn.execute(
                f"DELETE FROM raw.{t} WHERE {_q(key)} IN (SELECT {_q(key)} FROM raw.{ids})"
            )
            conn.execute(f"INSERT INTO raw.{t} ({col_list}) SELECT {col_list} FROM raw.{stg}")
        return conn.execute(f"SELECT count(*) FROM raw.{t}").fetchone()[0]


def load_raw(
    parquet_dir: Path,
    dsn: str,
    only: set[str] | None = None,
    in_place: bool = False,
    merge: bool = False,
) -> dict[str, int]:
    """Replace `raw.<name>` in PostgreSQL with each `<name>.parquet`; returns row counts.

    `only` restricts the load to the named parquet stems. `in_place` reloads an existing table
    with TRUNCATE + INSERT instead of DROP ... CASCADE, so dependent dbt views survive.
    `merge` treats the parquet files as an increment: rows are upserted into the existing
    tables by `nct_id` (`pmid` for OpenAlex works) instead of replacing them; a table that does
    not exist yet is simply created from the increment. Every table is merged atomically.
    Idempotent: tables are dropped (with dependent views) and recreated, the schema is created if missing.
    """
    files = sorted(Path(parquet_dir).glob("*.parquet"))
    if only is not None:
        files = [f for f in files if f.stem in only]
    if not files:
        raise FileNotFoundError(f"no *.parquet files in {parquet_dir}")
    con = duckdb.connect()
    con.execute("INSTALL postgres")
    con.execute("LOAD postgres")
    con.execute("ATTACH ? AS pg (TYPE postgres)", [dsn])
    con.execute("CREATE SCHEMA IF NOT EXISTS pg.raw")
    counts: dict[str, int] = {}
    if merge:
        if not (Path(parquet_dir) / "studies.parquet").exists():
            raise FileNotFoundError(f"{parquet_dir}/studies.parquet is needed to merge")
        names = [f.stem for f in files]
        for f in files:
            stg = _q(f"_stg_{f.stem}")
            con.execute("CALL postgres_execute('pg', ?)", [f"DROP TABLE IF EXISTS raw.{stg}"])
            con.execute(f"CREATE TABLE pg.raw.{stg} AS SELECT * FROM read_parquet(?)", [str(f)])
        con.close()
        try:
            for name in names:
                counts[name] = _merge_table(dsn, name)
        finally:
            import psycopg

            with psycopg.connect(dsn, autocommit=True) as conn:
                for name in names:
                    conn.execute(f"DROP TABLE IF EXISTS raw.{_q('_stg_' + name)}")
        return counts
    for f in files:
        if in_place and _table_exists(con, f.stem):
            con.execute("CALL postgres_execute('pg', ?)", [f"TRUNCATE TABLE raw.{_q(f.stem)}"])
            con.execute(
                f"INSERT INTO pg.raw.{_q(f.stem)} BY NAME SELECT * FROM read_parquet(?)",
                [str(f)],
            )
            counts[f.stem] = con.execute(f"SELECT count(*) FROM pg.raw.{_q(f.stem)}").fetchone()[0]
            continue
        # dbt staging views read raw.*; CASCADE drops them (the next dbt build recreates them)
        con.execute(
            "CALL postgres_execute('pg', ?)", [f"DROP TABLE IF EXISTS raw.{_q(f.stem)} CASCADE"]
        )
        con.execute(
            f"CREATE OR REPLACE TABLE pg.raw.{_q(f.stem)} AS SELECT * FROM read_parquet(?)",
            [str(f)],
        )
        counts[f.stem] = con.execute(f"SELECT count(*) FROM pg.raw.{_q(f.stem)}").fetchone()[0]
    con.close()
    return counts


def main(argv: list[str] | None = None) -> dict[str, int]:
    ap = argparse.ArgumentParser(description="Load Parquet files into PostgreSQL schema raw")
    ap.add_argument("--parquet-dir", type=Path, default=config.PARQUET_DIR / config.SNAPSHOT_DATE)
    ap.add_argument("--merge", action="store_true", help="upsert an increment by nct_id")
    args = ap.parse_args(argv)
    counts = load_raw(args.parquet_dir, config.pg_dsn(), merge=args.merge)
    for name, n in counts.items():
        print(f"raw.{name}: {n}")
    return counts


if __name__ == "__main__":
    main()
