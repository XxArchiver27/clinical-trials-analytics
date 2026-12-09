"""Excel summary on tiny DataFrames (no database)."""

from __future__ import annotations

import pandas as pd
import pytest
from openpyxl import load_workbook

from clinical_trials.reporting import excel

FINDINGS = {
    "landscape": {
        "n_studies": 615411,
        "n_interventional": 469656,
        "n_final_interventional": 308663,
        "n_stopped_interventional": 44394,
        "share_stopped_final": {"value": 0.143827, "low": 0.142593, "high": 0.145069},
        "snapshot_date": "2026-12-09",
    },
    "why_stopped": {
        "n_with_reason": 39680,
        "share_by_category": {"enrollment": {"value": 0.327545, "low": 0.32, "high": 0.33}},
    },
    "results_reporting": {
        "share_completed_without_results_2008_2024": {"value": 0.723459},
        "adjusted_or_industry_vs_other": {"value": 3.083351, "low": 3.006, "high": 3.162},
        "median_results_delay_days": 655.0,
    },
    "risk_model": {
        "gini_scorecard_test": 0.284341,
        "gini_catboost_test": 0.302707,
        "psi_train_test": 0.112507,
    },
}

TABLES = {
    "Области": pd.DataFrame(
        {
            "Область": ["онкология", "инфекции"],
            "Итоговых исследований": [100, 80],
            "Остановлено": [25, 10],
            "Доля остановленных": [0.25, 0.125],
            "ДИ 95%, от": [0.2, 0.07],
            "ДИ 95%, до": [0.3, 0.2],
        }
    ),
    "Причины остановки": pd.DataFrame(
        {
            "Категория причины": ["набор участников", "безопасность"],
            "Остановлено": [30, 4],
            "Доля, все спонсоры": [0.33, 0.04],
        }
    ),
    "Спонсоры": pd.DataFrame(
        {
            "Тип спонсора": ["индустрия", "NIH"],
            "Итоговых исследований": [50, 40],
            "Доля остановленных": [0.2, 0.1],
            "Доля без результатов, 2008–2024": [0.5, 0.4],
            "Доля без результатов, все годы (вкл. до 2008)": [0.6, 0.7],
        }
    ),
    "Модель риска": pd.DataFrame(
        {
            "Признак": ["area", "area"],
            "Корзина": ["онкология", "инфекции"],
            "Исследований": [10, 20],
            "Доля остановленных": [0.3, 0.1],
            "WoE": [-0.4, 0.5],
            "Баллы": [90.5, 110.25],
        }
    ),
}


@pytest.fixture
def wb(tmp_path):
    path = excel.build_summary(FINDINGS, TABLES, tmp_path / "summary.xlsx")
    return load_workbook(path)


def test_sheets_present(wb):
    assert wb.sheetnames == ["Сводка", "Области", "Причины остановки", "Спонсоры", "Модель риска"]


def _value_next_to(ws, label):
    for row in ws.iter_rows(min_row=2):
        if row[0].value == label:
            return row[1]
    raise AssertionError(label)


def test_summary_values_match_findings(wb):
    ws = wb["Сводка"]
    land = FINDINGS["landscape"]
    assert _value_next_to(ws, "Исследований в реестре").value == land["n_studies"]
    assert _value_next_to(ws, "Доля остановленных").value == land["share_stopped_final"]["value"]
    gini = _value_next_to(ws, "Gini скоринговой карты на тесте")
    assert gini.value == FINDINGS["risk_model"]["gini_scorecard_test"]
    assert _value_next_to(ws, "Исследований в реестре").number_format == "#,##0"
    assert _value_next_to(ws, "Доля остановленных").number_format == "0.0%"
    assert "2026-12-09" in " ".join(str(c.value) for r in ws.iter_rows() for c in r if c.value)


def test_has_conditional_formatting_and_chart(wb):
    for name in ("Области", "Причины остановки"):
        ws = wb[name]
        assert len(ws._charts) == 1
        assert ws.freeze_panes == "A2"
    assert len(wb["Области"].conditional_formatting) >= 1
    assert len(wb["Спонсоры"].conditional_formatting) >= 1
    assert wb["Области"]["D2"].number_format == "0.0%"
    assert wb["Области"]["D2"].value == 0.25
    sp = [c.value for c in wb["Спонсоры"][1]]
    assert "Доля без результатов, 2008–2024" in sp
    for name, col in (("Области", "D"), ("Причины остановки", "C")):
        ref = wb[name]._charts[0].series[0].val.numRef.f
        assert f"${col}$2" in ref and "$A" not in ref


def test_sponsors_table_window_and_omitted():
    final = pd.DataFrame(
        {
            "lead_sponsor_class": ["INDUSTRY", "UNKNOWN"],
            "n_final": [2000, 50],
            "n_stopped": [300, 5],
        }
    )
    res = pd.DataFrame(
        {
            "lead_sponsor_class": ["INDUSTRY", "UNKNOWN"],
            "n_completed": [1800, 43],
            "n_no_results": [1000, 30],
            "n_w": [1500, 40],
            "n_no_results_w": [700, 20],
        }
    )
    t = excel.sponsors_table(final, res)
    assert t["Тип спонсора"].tolist() == ["индустрия"]
    assert t.at[0, "Доля без результатов, 2008–2024"] == pytest.approx(700 / 1500)
    assert "UNKNOWN 43" in t.attrs["notes"][1]


def test_scorecard_view_labels():
    pts = pd.DataFrame(
        {
            "feature": ["phase_group", "intervention_types"],
            "bin": ["(rare)", "DRUG|OTHER"],
            "n": [10, 10],
            "events": [2, 3],
            "event_rate": [0.2, 0.3],
            "woe": [0.1, -0.1],
            "points": [50.0, 45.0],
        }
    )
    v = excel.scorecard_view(pts, 10)
    assert v["Признак"].tolist() == ["фаза", "типы вмешательств"]
    assert v["Корзина"].tolist() == ["(редкие значения)", "препарат + прочее"]


def test_rebuild_is_byte_identical(tmp_path):
    a = excel.build_summary(FINDINGS, TABLES, tmp_path / "a.xlsx").read_bytes()
    b = excel.build_summary(FINDINGS, TABLES, tmp_path / "b.xlsx").read_bytes()
    assert a == b
