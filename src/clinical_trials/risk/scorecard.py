"""WoE / logistic-regression scorecard for "will the trial be stopped" (event = 1 = stopped).

Conventions
-----------
* WoE = ln(share_of_non_events / share_of_events) per bin; positive = safer than average.
  Empty cells are smoothed: 0.5 is added to each bin's event and non-event counts, and the
  totals grow by 0.5 per bin, so shares stay well-defined (`smooth` in `woe_iv`).
* IV = sum over bins of (share_non_events - share_events) * WoE.
* Missing values form their own bin "(missing)". Numeric features use quantile bins, merged
  with neighbours until WoE is monotone and every bin holds >= `min_share` of rows;
  categorical features send rare categories (< `min_share`) to "(rare)". The parentheses keep
  these sentinels distinct from real category values such as "OTHER".
* The model is a logistic regression of the event on the WoE-transformed features:
  logit P(stopped) = b0 + sum_j b_j * WoE_j.
* Points follow the credit-scoring convention, HIGHER points = LOWER risk of being stopped:
  score = offset + factor * (-logit), factor = PDO / ln 2, offset = 600 - factor * ln(50),
  so 600 points <-> odds (completed : stopped) = 50 : 1 and every +20 points (PDO) doubles
  those odds. The score is split into per-bin points: the intercept and offset are spread
  evenly across features, so the total score is the sum of the points of the bins hit.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BASE_POINTS = 600.0
BASE_ODDS = 50.0  # completed : stopped
PDO = 20.0
MISSING = "(missing)"
OTHER = "(rare)"


def woe_iv(events, nonevents, smooth: float = 0.5) -> pd.DataFrame:
    """WoE and per-bin IV contribution from per-bin counts (with additive smoothing)."""
    ev = np.asarray(events, dtype=float) + smooth
    ne = np.asarray(nonevents, dtype=float) + smooth
    k = len(ev)
    dist_ev = ev / (np.sum(events) + smooth * k)
    dist_ne = ne / (np.sum(nonevents) + smooth * k)
    woe = np.log(dist_ne / dist_ev)
    return pd.DataFrame({"woe": woe, "iv": (dist_ne - dist_ev) * woe})


def _table(labels: pd.Series, y: pd.Series, order: list[str]) -> pd.DataFrame:
    grp = pd.DataFrame({"bin": labels.to_numpy(), "y": y.to_numpy()}).groupby("bin", sort=False)[
        "y"
    ]
    t = pd.DataFrame({"n": grp.size(), "events": grp.sum()}).reindex(order)
    t["events"] = t["events"].astype(int)
    t = t.reset_index().rename(columns={"index": "bin"})
    wi = woe_iv(t["events"], t["n"] - t["events"])
    t["woe"], t["iv"] = wi["woe"], wi["iv"]
    return t


def _numeric_edges(x: pd.Series, y: pd.Series, max_bins: int, min_share: float) -> np.ndarray:
    xv, yv = x.dropna().to_numpy(float), y[x.notna()].to_numpy(float)
    qs = np.unique(np.quantile(xv, np.linspace(0, 1, max_bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], qs, [np.inf]])
    total = len(x)

    def stats(e):
        idx = np.clip(np.searchsorted(e, xv, side="left") - 1, 0, len(e) - 2)
        n = np.bincount(idx, minlength=len(e) - 1).astype(float)
        ev = np.bincount(idx, weights=yv, minlength=len(e) - 1)
        return n, ev

    while len(edges) > 2:
        n, ev = stats(edges)
        small = np.where(n < min_share * total)[0]
        if len(small):  # merge the smallest bin with its smaller neighbour
            i = small[np.argmin(n[small])]
            if i == 0:
                j = 1
            elif i == len(n) - 1:
                j = i - 1
            else:
                j = i - 1 if n[i - 1] <= n[i + 1] else i + 1
            edges = np.delete(edges, max(i, j))
            continue
        woe = woe_iv(ev, n - ev)["woe"].to_numpy()
        d = np.diff(woe)
        if len(d) == 0:
            break
        direction = 1.0 if woe[-1] >= woe[0] else -1.0
        bad = np.where(d * direction < 0)[0]
        if not len(bad):
            break
        edges = np.delete(edges, bad[0] + 1)
    return edges


def _label_numeric(x: pd.Series, edges: np.ndarray) -> pd.Series:
    names = [f"({edges[i]:g}, {edges[i + 1]:g}]" for i in range(len(edges) - 1)]
    idx = np.clip(np.searchsorted(edges, x.to_numpy(float), side="left") - 1, 0, len(names) - 1)
    lab = pd.Series(np.array(names, dtype=object)[idx], index=x.index)
    return lab.where(x.notna(), MISSING)


def _label_categorical(x: pd.Series, keep: set[str]) -> pd.Series:
    s = x.astype("string")
    lab = s.where(s.isin(keep), OTHER).astype(object)
    return lab.where(x.notna(), MISSING)


def _fit_bins(x: pd.Series, y: pd.Series, max_bins: int, min_share: float):
    """Return (bins table, labeller) where labeller maps a Series to bin labels."""
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
        edges = _numeric_edges(x, y, max_bins, min_share)

        def label(s: pd.Series) -> pd.Series:
            return _label_numeric(s, edges)

        order = [f"({edges[i]:g}, {edges[i + 1]:g}]" for i in range(len(edges) - 1)]
    else:
        share = x.astype("string").value_counts(normalize=True)
        keep = set(share[share >= min_share].index)

        def label(s: pd.Series) -> pd.Series:
            return _label_categorical(s, keep)

        order = None
    labels = label(x)
    if order is None:
        order = sorted(labels.unique(), key=lambda b: (b in (OTHER, MISSING), b))
    elif x.isna().any():
        order = [*order, MISSING]
    order = [b for b in order if (labels == b).any()]
    return _table(labels, y, order), label


def woe_bins(x: pd.Series, y: pd.Series, *, max_bins: int = 6, min_share: float = 0.05):
    """Bin one feature and return a DataFrame with columns bin, n, events, woe, iv."""
    return _fit_bins(x, y, max_bins, min_share)[0]


def information_value(bins: pd.DataFrame) -> float:
    return float(bins["iv"].sum())


def gini(y_true, score) -> float:
    """Gini = 2*AUC - 1; `score` must rise with the event (stopped) probability."""
    return float(2 * roc_auc_score(y_true, score) - 1)


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population stability index with quantile bins of `expected` (epsilon-floored shares)."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    cuts = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1]))
    pe = np.bincount(np.searchsorted(cuts, e, side="left"), minlength=len(cuts) + 1) / len(e)
    pa = np.bincount(np.searchsorted(cuts, a, side="left"), minlength=len(cuts) + 1) / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


class Scorecard:
    """WoE + logistic regression scorecard; see the module docstring for the scale."""

    def __init__(self, *, max_bins: int = 6, min_share: float = 0.05, C: float = 10.0):
        self.max_bins, self.min_share, self.C = max_bins, min_share, C

    def _woe_matrix(self, X: pd.DataFrame) -> np.ndarray:
        cols = []
        for f in self.features_:
            lab = self.labellers_[f](X[f])
            cols.append(lab.map(self.woe_maps_[f]).fillna(0.0).to_numpy(float))
        return np.column_stack(cols)

    def fit(self, X: pd.DataFrame, y) -> Scorecard:
        y = pd.Series(np.asarray(y), index=X.index)
        self.features_ = list(X.columns)
        self.bins_, self.labellers_, self.woe_maps_ = {}, {}, {}
        for f in self.features_:
            bins, label = _fit_bins(X[f], y, self.max_bins, self.min_share)
            self.bins_[f], self.labellers_[f] = bins, label
            self.woe_maps_[f] = dict(zip(bins["bin"], bins["woe"], strict=True))
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(self._woe_matrix(X), y)
        positive = [f for f, c in zip(self.features_, self.model_.coef_[0], strict=True) if c > 0]
        if positive:
            warnings.warn(
                f"positive coefficient on WoE for {positive}: their points run against the "
                "event rate (typically collinear features); inspect points_table()",
                UserWarning,
                stacklevel=2,
            )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """P(stopped) as a 1-D array (not the sklearn n x 2 layout)."""
        return self.model_.predict_proba(self._woe_matrix(X))[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Total points; higher = lower risk of being stopped."""
        logit = self.model_.decision_function(self._woe_matrix(X))
        factor = PDO / np.log(2)
        return BASE_POINTS - factor * np.log(BASE_ODDS) - factor * logit

    def points_table(self) -> pd.DataFrame:
        factor = PDO / np.log(2)
        offset = BASE_POINTS - factor * np.log(BASE_ODDS)
        k = len(self.features_)
        b0 = float(self.model_.intercept_[0])
        rows = []
        for f, coef in zip(self.features_, self.model_.coef_[0], strict=True):
            for r in self.bins_[f].itertuples():
                pts = offset / k - factor * (b0 / k + coef * r.woe)
                rows.append((f, r.bin, r.n, r.events / r.n, r.woe, float(coef), pts))
        cols = ["feature", "bin", "n", "event_rate", "woe", "coef", "points"]
        return pd.DataFrame(rows, columns=cols)

    def iv_table(self) -> pd.DataFrame:
        iv = {f: information_value(b) for f, b in self.bins_.items()}
        return pd.Series(iv, name="iv").sort_values(ascending=False).rename_axis("feature")
