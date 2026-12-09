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


def load_raw(
    parquet_dir: Path, dsn: str, only: set[str] | None = None, in_place: bool = False
) -> dict[str, int]:
    """Replace `raw.<name>` in PostgreSQL with each `<name>.parquet`; returns row counts.

    `only` restricts the load to the named parquet stems. `in_place` reloads an existing table
    with TRUNCATE + INSERT instead of DROP ... CASCADE, so dependent dbt views survive.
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
    args = ap.parse_args(argv)
    counts = load_raw(args.parquet_dir, config.pg_dsn())
    for name, n in counts.items():
        print(f"raw.{name}: {n}")
    return counts


if __name__ == "__main__":
    main()
