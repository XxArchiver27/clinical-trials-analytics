"""Feature guard for the risk model: only information known at registration is allowed.

`marts.model_features` carries `nct_id`, `start_year`, `target` plus the ALLOWED columns.
`start_year` is used only to split train/test by time and is never a model feature.
"""

from __future__ import annotations

import pandas as pd

ALLOWED: tuple[str, ...] = (
    "phase_group",
    "lead_sponsor_class",
    "sponsor_prior_studies",
    "area",
    "intervention_types",
    "allocation",
    "masking",
    "primary_purpose",
    "registration_year",
    "n_conditions",
    "n_interventions",
)

# The columns forbidden by the dbt test assert_model_features_no_leaky_columns, plus the
# outcome itself (overall_status) and the stop explanation (why_stopped).
LEAKY: tuple[str, ...] = (
    "enrollment_count",
    "n_sites",
    "n_countries",
    "n_collaborators",
    "duration_days",
    "has_results",
    "completion_date",
    "primary_completion_date",
    "overall_status",
    "why_stopped",
)

TARGET = "target"
TIME_COLUMN = "start_year"


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the ALLOWED columns plus `start_year` and `target` (those two only if present).

    Raises ValueError if any LEAKY column is present in `df` or an ALLOWED column is missing.
    Other columns (e.g. `nct_id`) are dropped.
    """
    leaked = [c for c in LEAKY if c in df.columns]
    if leaked:
        raise ValueError(f"leaky columns in model frame: {leaked}")
    missing = [c for c in ALLOWED if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    keep = [*ALLOWED, *(c for c in (TIME_COLUMN, TARGET) if c in df.columns)]
    return df[keep].copy()


def split_by_time(
    df: pd.DataFrame,
    *,
    train_years: tuple[int, int] = (2008, 2014),
    test_years: tuple[int, int] = (2015, 2018),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by `start_year`; both ranges are inclusive, rows outside both are dropped."""
    year = df[TIME_COLUMN]
    train = df[year.between(*train_years)]
    test = df[year.between(*test_years)]
    return train.copy(), test.copy()
