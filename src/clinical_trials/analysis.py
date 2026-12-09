"""Helpers shared by the notebooks: PostgreSQL queries, chart style, findings registry."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clinical_trials.config import project_path

REPORTS = project_path("reports")
FIGURES = REPORTS / "figures"
FINDINGS = REPORTS / "findings.json"

# Fixed categorical order (validated palette, light surface). Colour follows the entity.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "figure.figsize": (10, 4.5),
            "figure.dpi": 110,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.grid": True,
            "grid.color": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "font.size": 10,
        }
    )
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def q(sql: str, **params: Any) -> pd.DataFrame:
    """Run a query against PostgreSQL; parameters are referenced as `%(name)s`."""
    import psycopg

    from clinical_trials.config import pg_dsn

    with psycopg.connect(pg_dsn()) as conn, conn.cursor() as cur:
        cur.execute(sql, params or None)
        cols = [d.name for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=cols)
    for c in df.columns:  # pandas extension dtypes → numpy (statsmodels/patsy expect these)
        dt = str(df[c].dtype)
        if dt == "boolean":
            df[c] = df[c].astype(bool) if not df[c].isna().any() else df[c].astype(object)
        elif dt[:3] in ("Int", "UIn", "Flo"):
            df[c] = df[c].astype(float if df[c].isna().any() or dt[:3] == "Flo" else "int64")
        elif dt.startswith("string") or dt == "str":
            df[c] = df[c].astype(object)
        elif dt == "object":  # PostgreSQL numeric arrives as Decimal
            vals = df[c].dropna()
            if len(vals) and all(isinstance(v, Decimal) for v in vals):
                df[c] = df[c].astype(float)
    return df


def save_fig(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, np.ndarray, pd.Index)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return v.date().isoformat()
    return v


def record(section: str, **values: Any) -> dict:
    """Merge values into reports/findings.json under `section` (read by tests and the memo)."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = json.loads(FINDINGS.read_text()) if FINDINGS.exists() else {}
    data.setdefault(section, {}).update(_plain(values))
    FINDINGS.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))
    return data[section]


def wilson(k: int, n: int, alpha: float = 0.05) -> dict[str, float]:
    """Share k/n with a Wilson (1 - alpha) interval, as {"value", "low", "high"}."""
    from statsmodels.stats.proportion import proportion_confint

    low, high = proportion_confint(int(k), int(n), alpha=alpha, method="wilson")
    return {"value": k / n, "low": float(low), "high": float(high)}


def ru_int(v: float) -> str:
    """Integer with a space as the thousands separator: 615411 -> '615 411'."""
    return f"{round(float(v)):,}".replace(",", " ")


def ru_num(v: float, digits: int = 1) -> str:
    """Number with a decimal comma: 0.283 -> '0,3'."""
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",")


def ru_pct(v: float, digits: int = 1) -> str:
    """Share as a percentage with a decimal comma: 0.1442 -> '14,4%'."""
    return f"{ru_num(v * 100, digits)}%"
