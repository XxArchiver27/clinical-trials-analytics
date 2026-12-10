"""CSV exports for a Yandex DataLens dashboard: reports/datalens/*.csv.

The four files mirror the cubes of the static dashboard (`dashboard.build`) and reuse its
queries, so the numbers match. Only aggregates are written: no `nct_id`, no row ids, no free
text. Counts (numerators and denominators) are exported, never only shares, so DataLens can
compute `SUM(num) / SUM(den)` under any filter. UTF-8, delimiter `,`, dates in ISO format.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from clinical_trials.config import project_path
from clinical_trials.dashboard import build

OUT_DIR = project_path("reports", "datalens")
FILES = ("area_year.csv", "stop_reasons.csv", "results.csv", "registrations.csv")
KEY = ["area", "phase_group", "sponsor_class", "start_year", "start_year_label"]


def year_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the dashboard's integer year (with sentinels) by an ISO date and a label."""
    year = df["year"].astype(int)
    iso = pd.to_datetime(year.astype(str) + "-01-01").dt.strftime("%Y-%m-%d")
    label = year.astype(str)
    label = label.mask(year == build.YEAR_MIN, f"до {build.YEAR_MIN + 1}")
    label = label.mask(year == build.YEAR_MAX, f"{build.YEAR_MAX}+")
    label = label.mask(year == build.YEAR_NONE, "нет даты")
    out = df.drop(columns="year").rename(
        columns={"phase": "phase_group", "sponsor": "sponsor_class"}
    )
    out.insert(3, "start_year", iso.mask(year == build.YEAR_NONE, ""))
    out.insert(4, "start_year_label", label)
    return out


def _sorted(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return df.dropna(subset=["area"]).sort_values(by, kind="stable").reset_index(drop=True)


def tables(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Shape the dashboard's aggregate frames into the four CSV tables."""
    area_year = year_columns(frames["studies"]).rename(
        columns={
            "n": "n_studies",
            "n_completed": "n_completed",
            "n_stopped": "n_stopped_all_types",
            "n_active": "n_active",
            "n_final_i": "n_final",
            "n_stopped_i": "n_stopped",
        }
    )
    stops = year_columns(frames["stops"]).rename(columns={"n": "n_with_reason"})
    results = year_columns(frames["results"]).rename(
        columns={"n": "n_completed", "n_no_results": "n_no_results"}
    )
    results["n_with_results"] = results["n_completed"] - results["n_no_results"]
    regs = frames["registrations"].rename(columns={"n": "n_registered"})
    regs["month"] = regs["month"] + "-01"
    by = [*KEY[:3], "start_year"]
    return {
        "area_year.csv": _sorted(area_year, by),
        "stop_reasons.csv": _sorted(stops, [*by, "category"]),
        "results.csv": _sorted(results, by),
        "registrations.csv": _sorted(regs, ["month", "area"]),
    }


def write_csvs(frames: dict[str, pd.DataFrame], out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in tables(frames).items():
        path = out_dir / name
        df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        paths.append(path)
    return paths


def export_csv(dsn: str, out_dir: Path = OUT_DIR) -> list[Path]:
    """Aggregate the marts in PostgreSQL and write the four DataLens CSV files."""
    return write_csvs(build.fetch_frames(dsn), out_dir)


def main() -> None:
    from clinical_trials.config import pg_dsn

    for p in export_csv(pg_dsn()):
        rows = sum(1 for _ in p.open("rb")) - 1
        print(f"{p}  {rows} строк  {p.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
