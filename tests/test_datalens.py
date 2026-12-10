"""DataLens CSV exports on tiny DataFrames (no database)."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest
from test_dashboard import frames

from clinical_trials.reporting import datalens


@pytest.fixture
def out(tmp_path: Path) -> Path:
    f = frames()
    f["results"] = f["results"].assign(year=[1997, 2011])  # one study without a start date
    datalens.write_csvs(f, tmp_path)
    return tmp_path


def test_csv_no_row_ids(out: Path) -> None:
    for name in datalens.FILES:
        text = (out / name).read_text("utf-8")
        header = text.splitlines()[0].split(",")
        assert not {"nct_id", "id", "why_stopped"} & set(header)
        assert "NCT0" not in text


def test_csv_utf8_header(out: Path) -> None:
    for name in datalens.FILES:
        raw = (out / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")  # no BOM
        with (out / name).open(encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        assert all(h.isascii() and h == h.lower() and " " not in h for h in header)
    text = (out / "area_year.csv").read_text("utf-8")
    assert "онкология" in text


def test_dates_are_iso(out: Path) -> None:
    ay = pd.read_csv(out / "area_year.csv", keep_default_na=False)
    assert set(ay["start_year"]) == {"2010-01-01", "2011-01-01"}
    reg = pd.read_csv(out / "registrations.csv")
    assert list(reg["month"]) == ["2010-01-01", "2010-02-01"]
    res = pd.read_csv(out / "results.csv", keep_default_na=False)
    assert "" in set(res["start_year"]) and "нет даты" in set(res["start_year_label"])


def test_totals_match_dashboard_cubes(out: Path) -> None:
    from clinical_trials.dashboard import build

    f = frames()
    ay = pd.read_csv(out / "area_year.csv")
    cube = build.cube(f["studies"], ["n", "n_final_i", "n_stopped_i"])
    assert ay["n_studies"].sum() == sum(cube["n"])
    assert ay["n_final"].sum() == sum(cube["n_final_i"])
    assert ay["n_stopped"].sum() == sum(cube["n_stopped_i"])
    stops = pd.read_csv(out / "stop_reasons.csv")
    assert stops["n_stopped"].sum() == f["stops"]["n"].sum()
    res = pd.read_csv(out / "results.csv", keep_default_na=False)
    assert (res["n_completed"] == res["n_no_results"] + res["n_with_results"]).all()


@pytest.mark.postgres
def test_export_csv_from_marts(tmp_path: Path) -> None:
    import psycopg

    from clinical_trials.config import pg_dsn

    dsn = pg_dsn()
    with psycopg.connect(dsn) as conn:
        ok = conn.execute("select to_regclass('marts.fct_studies')").fetchone()[0]
    if ok is None:
        pytest.skip("dbt marts are not built in the test database")
    paths = datalens.export_csv(dsn, tmp_path)
    assert [p.name for p in paths] == list(datalens.FILES)
    assert all(len(pd.read_csv(p)) > 0 for p in paths)
