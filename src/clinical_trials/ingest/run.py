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
    """Resolve RESULT PMIDs via OpenAlex with a resumable cache; a spent budget is not fatal."""
    refs = pd.read_parquet(parquet_dir / "references.parquet")
    refs = refs[(refs["reference_type"] == "RESULT") & refs["pmid"].notna()]
    return openalex.fetch_works_cached(
        sorted(set(refs["pmid"].astype(str))), parquet_dir / "openalex_cache"
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["full", "fixtures"], required=True)
    ap.add_argument("--since", help="only studies updated since this date (YYYY-MM-DD)")
    ap.add_argument("--skip-download", action="store_true", help="reuse data/raw/ctgov/<date>")
    ap.add_argument(
        "--download-only", action="store_true", help="download the snapshot and stop (no Postgres)"
    )
    ap.add_argument(
        "--skip-flatten",
        action="store_true",
        help="reuse existing data/parquet/<date>/*.parquet instead of flattening again",
    )
    ap.add_argument(
        "--openalex-only",
        action="store_true",
        help="only top up the OpenAlex cache and reload raw.openalex_works",
    )
    args = ap.parse_args(argv)
    if args.mode == "fixtures":
        for flag in ("since", "skip_download", "download_only", "skip_flatten", "openalex_only"):
            if getattr(args, flag):
                ap.error(f"--{flag.replace('_', '-')} is not valid with --mode fixtures")
    if args.openalex_only and (args.since or args.download_only):
        ap.error("--openalex-only cannot be combined with --since or --download-only")
    return args


def main(argv: list[str] | None = None) -> dict[str, int]:
    args = _parse_args(argv)

    raw_dir = config.RAW_DIR / "ctgov" / config.SNAPSHOT_DATE
    if args.mode == "fixtures":
        src, parquet_dir = config.FIXTURES_DIR, config.PARQUET_DIR / "fixtures"
    else:
        src, parquet_dir = raw_dir, config.PARQUET_DIR / config.SNAPSHOT_DATE
        if not args.skip_download and not args.openalex_only:
            n = ctgov.download_snapshot(raw_dir, since=args.since)
            print(f"downloaded {n} studies -> {raw_dir}")
        if args.download_only:
            return {}

    flat = None
    if not (args.skip_flatten or args.openalex_only):
        flat = flatten.flatten(src, parquet_dir)
    works = _works_from_fixture() if args.mode == "fixtures" else _works_from_api(parquet_dir)
    works.to_parquet(parquet_dir / WORKS_FILE, index=False)

    only = {Path(WORKS_FILE).stem} if args.openalex_only else None
    counts = load.load_raw(parquet_dir, config.pg_dsn(), only=only, in_place=args.openalex_only)
    if flat is not None:
        print(f"flattened: {flat}")
    for name, n in counts.items():
        print(f"raw.{name}: {n}")
    if args.openalex_only:
        print("run `make dbt` to refresh marts")
    return counts


if __name__ == "__main__":
    main()
