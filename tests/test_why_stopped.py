"""Rule-based why_stopped classifier: unit cases, accuracy on the hand-labelled sample."""

from __future__ import annotations

import pandas as pd
import psycopg
import pytest

from clinical_trials import config
from clinical_trials.text import why_stopped as ws

LABELLED = config.FIXTURES_DIR / "why_stopped_labelled.csv"


def _labelled() -> pd.DataFrame:
    return pd.read_csv(LABELLED, keep_default_na=False)


def test_not_stated():
    assert ws.classify(None) == ws.classify("") == ws.classify("  ") == "not_stated"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Slow ACCRUAL", "enrollment"),
        ("Lack of funding", "funding"),
        ("Sponsor decision based on portfolio prioritization", "business"),
        ("futility at interim analysis", "efficacy"),
        ("serious adverse events", "safety"),
        ("COVID-19 pandemic", "covid19"),
        ("PI left the institution", "operational"),
        ("see details", "other"),
        ("Sponsor decision, not for safety reasons.", "business"),
        ("Slow recruitment and lack of funding", "enrollment"),
        ("Lack of efficacy and safety concerns", "safety"),
    ],
)
def test_examples(text, expected):
    assert ws.classify(text) == expected
    assert ws.classify(text) in ws.CATEGORIES


def test_classify_series():
    s = pd.Series(["slow accrual", None], index=[5, 7])
    assert ws.classify_series(s).tolist() == ["enrollment", "not_stated"]


def test_labelled_sample_shape():
    df = _labelled()
    assert 300 <= len(df) <= 400
    assert (df["split"] == "holdout").sum() == 100
    assert set(df["split"]) == {"dev", "holdout"}
    assert set(df["label"]) <= set(ws.CATEGORIES)


def _accuracy(df: pd.DataFrame) -> float:
    return float((ws.classify_series(df["why_stopped"]) == df["label"]).mean())


def test_accuracy_on_labelled_sample():
    df = _labelled()
    holdout = df[df["split"] == "holdout"]
    acc = _accuracy(holdout)
    print(f"holdout accuracy {acc:.3f}, dev accuracy {_accuracy(df[df['split'] == 'dev']):.3f}")
    assert acc >= 0.85


@pytest.mark.postgres
def test_write_categories_replaces_table():
    dsn = config.pg_dsn()
    with psycopg.connect(dsn, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS marts")
        conn.execute("DROP TABLE IF EXISTS marts.fct_stop_reasons")
        conn.execute("CREATE TABLE marts.fct_stop_reasons (nct_id text, why_stopped text)")
        conn.execute(
            "INSERT INTO marts.fct_stop_reasons VALUES "
            "('NCT1', 'Slow accrual'), ('NCT2', 'Lack of funding'), ('NCT3', '  ')"
        )
    assert ws.write_categories(dsn) == 3
    with psycopg.connect(dsn, autocommit=True) as conn:
        got = dict(conn.execute("SELECT nct_id, category FROM marts.stop_reason_category"))
        assert got == {"NCT1": "enrollment", "NCT2": "funding", "NCT3": "not_stated"}
        conn.execute("DELETE FROM marts.fct_stop_reasons WHERE nct_id <> 'NCT1'")
    assert ws.write_categories(dsn) == 1  # rerun replaces, not appends
    with psycopg.connect(dsn) as conn:
        assert conn.execute("SELECT count(*) FROM marts.stop_reason_category").fetchone()[0] == 1
