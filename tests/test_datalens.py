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
    assert stops["n_with_reason"].sum() == f["stops"]["n"].sum()
    res = pd.read_csv(out / "results.csv", keep_default_na=False)
    assert (res["n_completed"] == res["n_no_results"] + res["n_with_results"]).all()


@pytest.mark.postgres
def test_export_csv_from_marts(tmp_path: Path) -> None:
    import psycopg

    from clinical_trials.config import pg_dsn

    dsn = pg_dsn()
    names = ("fct_studies", "stop_reason_category", "fct_results_reporting",
             "fct_registrations_monthly")  # fmt: skip
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
        for name in names:  # the isolated test database only; dbt may have left views here
            kind = conn.execute(
                "select relkind from pg_class where relnamespace = 'marts'::regnamespace "
                "and relname = %s",
                [name],
            ).fetchone()
            if kind:
                conn.execute(f"drop {'view' if kind[0] == 'v' else 'table'} marts.{name} cascade")
        conn.execute(
            "create table marts.fct_studies (nct_id text, area text, phase_group text, "
            "start_year int, lead_sponsor_class text, outcome text, study_type text, "
            "is_final boolean)"
        )
        conn.execute(
            "insert into marts.fct_studies values "
            "('NCT01','онкология','phase3',2010,'INDUSTRY','stopped','INTERVENTIONAL',true),"
            "('NCT02','онкология','phase3',2010,'INDUSTRY','completed','INTERVENTIONAL',true),"
            "('NCT03','другое','na',null,'OTHER','active','OBSERVATIONAL',false)"
        )
        conn.execute("create table marts.stop_reason_category (nct_id text, category text)")
        conn.execute("insert into marts.stop_reason_category values ('NCT01','safety')")
        conn.execute(
            "create table marts.fct_results_reporting "
            "(nct_id text, completion_year int, has_results boolean)"
        )
        conn.execute(
            "insert into marts.fct_results_reporting values "
            "('NCT01',2012,false),('NCT02',2013,true),('NCT03',2030,false)"
        )
        conn.execute(
            "create table marts.fct_registrations_monthly (month date, area text, n_registered int)"
        )
        conn.execute(
            "insert into marts.fct_registrations_monthly values "
            "('2010-01-01','онкология',5),('2010-02-01','другое',2)"
        )
    try:
        paths = datalens.export_csv(dsn, tmp_path)
        assert [p.name for p in paths] == list(datalens.FILES)
        d = {p.name: pd.read_csv(p, keep_default_na=False) for p in paths}
        assert all(len(df) > 0 for df in d.values())
        assert d["area_year.csv"]["n_studies"].sum() == 3
        assert d["area_year.csv"]["n_final"].sum() == 2
        assert d["area_year.csv"]["n_stopped"].sum() == 1
        assert list(d["stop_reasons.csv"]["n_with_reason"]) == [1]
        assert d["results.csv"]["n_completed"].sum() == 2  # completion 2030 is outside the window
        assert d["results.csv"]["n_no_results"].sum() == 1
        assert d["registrations.csv"]["n_registered"].sum() == 7
        assert "NCT0" not in "".join(p.read_text("utf-8") for p in paths)
    finally:
        with psycopg.connect(dsn, autocommit=True) as conn:
            for name in names:
                conn.execute(f"drop table if exists marts.{name} cascade")
