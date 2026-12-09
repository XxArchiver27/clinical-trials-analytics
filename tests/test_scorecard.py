import numpy as np
import pandas as pd
import pytest

from clinical_trials.risk import scorecard as sc


def _synthetic(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-1.5 + 1.2 * x)))
    y = pd.Series(rng.random(n) < p).astype(int)
    cat = pd.Series(rng.choice(["a", "b", "c"], n, p=[0.5, 0.3, 0.2]))
    return pd.DataFrame({"x": x, "cat": cat}), y


def test_gini_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert sc.gini(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert sc.gini(y, [0.5] * 4) == 0.0


def test_psi_identical_is_zero():
    s = pd.Series(np.random.default_rng(1).normal(size=2000))
    assert sc.psi(s, s) == 0.0


def test_psi_shifted_positive():
    rng = np.random.default_rng(2)
    assert sc.psi(pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(1, 1, 5000))) > 0.1


def test_woe_monotonic_for_numeric():
    X, y = _synthetic()
    bins = sc.woe_bins(X["x"], y)
    d = np.sign(np.diff(bins["woe"].to_numpy()))
    assert len(bins) >= 3 and (d == d[0]).all()
    assert bins["n"].sum() == len(X)


def test_woe_missing_and_other_bins():
    X, y = _synthetic()
    x = X["x"].mask(np.arange(len(X)) % 10 == 0)
    assert "(missing)" in set(sc.woe_bins(x, y)["bin"])
    cat = X["cat"].where(np.arange(len(X)) % 50 != 0, "rare")
    assert "(rare)" in set(sc.woe_bins(cat, y, min_share=0.05)["bin"])


def test_sentinels_do_not_clash_with_real_categories():
    X, y = _synthetic()
    cat = (
        X["cat"].where(np.arange(len(X)) % 3 != 0, "OTHER").where(np.arange(len(X)) % 50 != 0, "z")
    )
    bins = set(sc.woe_bins(cat, y, min_share=0.05)["bin"])
    assert {"OTHER", "(rare)"} <= bins


def test_fit_warns_on_positive_coefficient():
    rng = np.random.default_rng(3)
    n = 20000
    a = rng.normal(size=n)
    b = a + rng.normal(scale=0.3, size=n)
    y = pd.Series(rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 1.5 * (a - 0.9 * b))))).astype(int)
    X = pd.DataFrame({"a": a, "b": b})
    with pytest.warns(UserWarning, match="positive coefficient"):
        sc.Scorecard().fit(X, y)


def test_iv_known_value():
    # bin A: 10 events, 40 non; bin B: 10 events, 140 non
    wi = sc.woe_iv([10, 10], [40, 140], smooth=0)
    bins = pd.DataFrame({"bin": ["A", "B"], **wi.to_dict("list")})
    de, dn = np.array([0.5, 0.5]), np.array([40 / 180, 140 / 180])
    expected = float(np.sum((dn - de) * np.log(dn / de)))
    assert abs(sc.information_value(bins) - expected) < 1e-6
    assert abs(expected - 0.3479897) < 1e-6  # hand-computed


def test_points_table_monotonic_in_risk():
    X, y = _synthetic()
    card = sc.Scorecard().fit(X, y)
    t = card.points_table()
    for feat in ("x", "cat"):
        sub = t[(t.feature == feat) & (t.bin != "(missing)")].sort_values("event_rate")
        assert (np.diff(sub["points"]) <= 1e-9).all()  # riskier bin -> fewer points
    p = card.predict_proba(X)
    assert sc.gini(y, p) > 0.3
    assert sc.gini(y, -card.score(X)) > 0.3


def test_scale_600_at_50_to_1_and_pdo():
    X, y = _synthetic()
    card = sc.Scorecard().fit(X, y)
    logit = np.log(card.predict_proba(X) / (1 - card.predict_proba(X)))
    s = card.score(X)
    assert np.allclose(s, 600 - 20 / np.log(2) * (np.log(50) + logit))
    # points table sums to the score
    t = card.points_table()
    row = X.iloc[0]
    tot = sum(
        t[(t.feature == f) & (t.bin == card.labellers_[f](X[[f]].iloc[:1][f]).iloc[0])][
            "points"
        ].iloc[0]
        for f in X.columns
    )
    assert abs(tot - s[0]) < 1e-6 and row is not None
