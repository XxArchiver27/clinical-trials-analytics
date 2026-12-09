"""Dashboard build on tiny DataFrames (no database)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from clinical_trials.dashboard import build

FINDINGS = {
    "headline": {
        "adjusted_or": "3,08",
        "adjusted_or_text": "текст",
        "classifier_accuracy": "97% на 100 отложенных текстах (на рабочей выборке 90%)",
        "gini_scorecard": "0,28",
        "gini_catboost": "0,30",
        "gini_leaky": "0,72",
        "psi": "0,11",
        "n_studies": "10",
    },
    "risk_model": {
        "gini_scorecard_test_ci": [0.27, 0.3],
        "n_train": 100,
        "n_test": 50,
        "base_rate_test": 0.19,
        "iv_values": {"area": 0.1, "phase_group": 0.05},
        "top_iv_features": ["area", "phase_group"],
    },
}


def frames() -> dict[str, pd.DataFrame]:
    key = {
        "area": ["онкология", "другое"],
        "phase": ["phase3", "na"],
        "sponsor": ["INDUSTRY", "OTHER"],
        "year": [2010, 2011],
    }
    studies = pd.DataFrame(
        {
            **key,
            "n": [5, 3],
            "n_completed": [3, 2],
            "n_stopped": [1, 1],
            "n_active": [0, 0],
            "n_final_i": [4, 2],
            "n_stopped_i": [1, 1],
        }
    )
    stops = pd.DataFrame({**{k: v + v for k, v in key.items()},
                          "category": ["safety", "other", "enrollment", "other"], "n": [1, 2, 3, 4]})  # fmt: skip
    results = pd.DataFrame({**key, "n": [4, 2], "n_no_results": [3, 1]})
    regs = pd.DataFrame(
        {"month": ["2010-01", "2010-02"], "area": ["онкология", "другое"], "n": [7, 8]}
    )
    return {"studies": studies, "stops": stops, "results": results, "registrations": regs}


@pytest.fixture
def site(tmp_path: Path) -> Path:
    build.write_site(frames(), FINDINGS, tmp_path, snapshot_date="2026-12-09")
    return tmp_path


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def test_aggregates_have_no_row_level_ids(site: Path) -> None:
    for name in build.DATA_FILES:
        text = (site / "data" / f"{name}.json").read_text("utf-8")
        assert "nct_id" not in set(_walk_keys(json.loads(text)))
        assert "NCT0" not in text


def test_kpi_contains_snapshot_date(site: Path) -> None:
    kpi = json.loads((site / "data" / "kpi.json").read_text("utf-8"))
    assert kpi["snapshot_date"] == "2026-12-09"
    assert kpi["headline"]["adjusted_or_text"] == "текст"
    assert kpi["model"]["gini_scorecard_ci"] == "0,27–0,30"


def test_index_references_all_json(site: Path) -> None:
    html = (site / "index.html").read_text("utf-8")
    for name in build.DATA_FILES:
        assert name in html
    assert "plotly-2.35.2.min.js" in html


def test_json_size_under_limit(site: Path) -> None:
    for name in build.DATA_FILES:
        assert (site / "data" / f"{name}.json").stat().st_size < build.SIZE_LIMIT


def test_cube_codes_roundtrip() -> None:
    c = build.cube(frames()["results"], ["n", "n_no_results"])
    assert c["dims"]["area"][c["a"][0]] == "онкология"
    assert sum(c["n"]) == 6


def test_missing_start_year_is_its_own_bucket() -> None:
    # greatest()/least() ignore NULL in PostgreSQL, so the NULL case must be handled explicitly
    assert build._YEAR.startswith("case when s.start_year is null then 1997")
    df = frames()["results"].assign(year=[build.YEAR_NONE, 2011])
    c = build.cube(df, ["n", "n_no_results"])
    assert c["y"][0] == build.YEAR_NONE
