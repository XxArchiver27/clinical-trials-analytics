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


def _works_from_api(parquet_dir: Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """Resolve RESULT PMIDs via OpenAlex with a resumable cache; a spent budget is not fatal."""
    refs = pd.read_parquet(parquet_dir / "references.parquet")
    refs = refs[(refs["reference_type"] == "RESULT") & refs["pmid"].notna()]
    return openalex.fetch_works_cached(
        sorted(set(refs["pmid"].astype(str))), cache_dir or parquet_dir / "openalex_cache"
    )


def _downloaded_since(raw_dir: Path) -> str | None:
    """`since` of the download kept in raw_dir (None: it was a full download or is missing)."""
    state = raw_dir / ctgov.STATE_FILE
    return json.loads(state.read_text()).get("since") if state.exists() else None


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
        "--skip-openalex",
        action="store_true",
        help="do not call OpenAlex; raw.openalex_works is left as it is (full mode only)",
    )
    ap.add_argument(
        "--openalex-only",
        action="store_true",
        help="only top up the OpenAlex cache and reload raw.openalex_works",
    )
    args = ap.parse_args(argv)
    if args.mode == "fixtures":
        for flag in (
            "since",
            "skip_download",
            "download_only",
            "skip_flatten",
            "openalex_only",
            "skip_openalex",
        ):
            if getattr(args, flag):
                ap.error(f"--{flag.replace('_', '-')} is not valid with --mode fixtures")
    if args.openalex_only and (args.since or args.download_only):
        ap.error("--openalex-only cannot be combined with --since or --download-only")
    return args


def main(argv: list[str] | None = None) -> dict[str, int]:
    """Run the ingest. The raw/parquet directories are keyed by `config.SNAPSHOT_DATE`.

    With `--since` the download is an increment that is merged into `raw.*` by nct_id; if
    `raw.studies` is empty or missing there is nothing to merge into, so the whole registry is
    downloaded and loaded instead. `--skip-download` merges iff the stored download was an
    increment (its `_state.json` records `since`).
    """
    args = _parse_args(argv)

    raw_dir = config.RAW_DIR / "ctgov" / config.SNAPSHOT_DATE
    merge = False
    if args.mode == "fixtures":
        src, parquet_dir = config.FIXTURES_DIR, config.PARQUET_DIR / "fixtures"
    else:
        src, parquet_dir = raw_dir, config.PARQUET_DIR / config.SNAPSHOT_DATE
        since = args.since
        if since and not load.raw_has_studies(config.pg_dsn()):
            print("raw.studies is empty or missing: ignoring --since, loading the full registry")
            since = None
        if not args.skip_download and not args.openalex_only:
            n = ctgov.download_snapshot(raw_dir, since=since)
            print(f"downloaded {n} studies -> {raw_dir}")
        if args.download_only:
            return {}
        merge = _downloaded_since(raw_dir) is not None and not args.openalex_only

    flat = None
    if not (args.skip_flatten or args.openalex_only):
        flat = flatten.flatten(src, parquet_dir)
    if args.mode == "fixtures":
        works = _works_from_fixture()
    elif args.skip_openalex:
        works = None
    else:
        # an increment only needs its own PMIDs; the cache is shared between runs
        cache = config.PARQUET_DIR / "openalex_cache" if merge else None
        works = _works_from_api(parquet_dir, cache)
    if works is not None:
        works.to_parquet(parquet_dir / WORKS_FILE, index=False)
    else:  # no works file: raw.openalex_works stays as it is
        (parquet_dir / WORKS_FILE).unlink(missing_ok=True)

    only = {Path(WORKS_FILE).stem} if args.openalex_only else None
    counts = load.load_raw(
        parquet_dir, config.pg_dsn(), only=only, in_place=args.openalex_only, merge=merge
    )
    if flat is not None:
        print(f"flattened: {flat}")
    print(f"mode: {'merge of an increment' if merge else 'replace'}")
    for name, n in counts.items():
        print(f"raw.{name}: {n}")
    if args.openalex_only:
        print("run `make dbt` to refresh marts")
    return counts


if __name__ == "__main__":
    main()
