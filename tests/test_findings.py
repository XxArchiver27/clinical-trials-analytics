"""Checks on reports/findings.json written by the notebooks (skipped until it exists)."""

import json

import pytest

from clinical_trials.analysis import FINDINGS

pytestmark = pytest.mark.skipif(not FINDINGS.exists(), reason="run `make notebooks` first")


@pytest.fixture(scope="module")
def findings():
    return json.loads(FINDINGS.read_text())


def test_risk_model_beats_random_and_no_leak(findings):
    r = findings["risk_model"]
    assert r["gini_scorecard_test"] > 0.1
    assert r["gini_catboost_test"] >= r["gini_scorecard_test"] - 0.05
    assert r["gini_with_leaky_test"] > r["gini_catboost_test"]


def _walk(node, path=""):
    if isinstance(node, dict):
        if {"value", "low", "high"} <= node.keys():
            yield path, node
        for k, v in node.items():
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk(v, f"{path}[{i}]")


def test_shares_are_probabilities(findings):
    checked = 0
    for section in ("landscape", "why_stopped", "results_reporting"):
        for path, node in _walk(findings[section], section):
            if "_or_" in path.rsplit(".", 1)[-1]:  # odds ratios are not bounded by 1
                assert node["low"] <= node["value"] <= node["high"], path
                assert node["low"] > 0, path
                continue
            assert 0 <= node["low"] <= node["value"] <= node["high"] <= 1, path
            checked += 1

        def scalars(n, p):
            if isinstance(n, dict):
                for k, v in n.items():
                    if k.startswith("share") and isinstance(v, (int, float)):
                        yield f"{p}.{k}", v
                    yield from scalars(v, f"{p}.{k}")
            elif isinstance(n, list):
                for i, v in enumerate(n):
                    yield from scalars(v, f"{p}[{i}]")

        for path, v in scalars(findings[section], section):
            assert 0 <= v <= 1, path
            checked += 1
    assert checked > 20


def test_classifier_accuracy_recorded(findings):
    assert findings["why_stopped"]["classifier_holdout_accuracy"] >= 0.85


def test_headline_numbers_in_readme(findings):
    from clinical_trials.config import project_path

    readme = project_path("README.md").read_text()
    missing = {k: v for k, v in findings["headline"].items() if v not in readme}
    assert not missing, missing
