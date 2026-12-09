"""Ingest CLI: ClinicalTrials.gov -> Parquet -> OpenAlex citations -> PostgreSQL raw schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from clinical_trials import config
from clinical_trials.ingest import ctgov, flatten, load, openalex

WORKS_FILE = "openalex_works.parquet"


def _works_from_fixture() -> pd.DataFrame:
    payload = json.loads((config.FIXTURES_DIR / "openalex_sample.json").read_text())
    return pd.DataFrame(payload["works"], columns=openalex.COLUMNS)


def _works_from_api(parquet_dir: Path) -> pd.DataFrame:
    refs = pd.read_parquet(parquet_dir / "references.parquet")
    refs = refs[(refs["reference_type"] == "RESULT") & refs["pmid"].notna()]
    return openalex.fetch_works(sorted(set(refs["pmid"].astype(str))))


def main(argv: list[str] | None = None) -> dict[str, int]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["full", "fixtures"], required=True)
    ap.add_argument("--since", help="only studies updated since this date (YYYY-MM-DD)")
    ap.add_argument("--skip-download", action="store_true", help="reuse data/raw/ctgov/<date>")
    ap.add_argument(
        "--download-only", action="store_true", help="download the snapshot and stop (no Postgres)"
    )
    args = ap.parse_args(argv)

    raw_dir = config.RAW_DIR / "ctgov" / config.SNAPSHOT_DATE
    if args.mode == "fixtures":
        src, parquet_dir = config.FIXTURES_DIR, config.PARQUET_DIR / "fixtures"
    else:
        src, parquet_dir = raw_dir, config.PARQUET_DIR / config.SNAPSHOT_DATE
        if not args.skip_download:
            n = ctgov.download_snapshot(raw_dir, since=args.since)
            print(f"downloaded {n} studies -> {raw_dir}")
        if args.download_only:
            return {}

    flat = flatten.flatten(src, parquet_dir)
    works = _works_from_fixture() if args.mode == "fixtures" else _works_from_api(parquet_dir)
    works.to_parquet(parquet_dir / WORKS_FILE, index=False)

    counts = load.load_raw(parquet_dir, config.pg_dsn())
    print(f"flattened: {flat}")
    for name, n in counts.items():
        print(f"raw.{name}: {n}")
    return counts


if __name__ == "__main__":
    main()
