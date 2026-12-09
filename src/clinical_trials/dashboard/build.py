"""Static dashboard: aggregate the marts into compact JSON cubes and write site/.

The browser filters (area, phase, sponsor class, start-year range) work on cubes keyed by
(area, phase, sponsor, start_year): no row-level data and no `nct_id` ever leaves the database.
Cubes are columnar: `dims` lists the category values, every other key is one column of integers.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from clinical_trials.analysis import FINDINGS, ru_num, ru_pct
from clinical_trials.config import SNAPSHOT_DATE, project_path

TEMPLATE = Path(__file__).with_name("template.html")
DATA_FILES = ("area_year", "stop_reasons", "results", "registrations", "kpi")
YEAR_NONE, YEAR_MIN, YEAR_MAX = 1997, 1998, 2027  # 1997 = нет даты, 1998 = до 1999, 2027 = 2027+
SPONSORS = ("INDUSTRY", "OTHER", "NIH", "OTHER_GOV", "NETWORK", "FED", "UNKNOWN")
PHASES = (
    "early_phase1", "phase1", "phase1_2", "phase2", "phase2_3", "phase3", "phase4", "na",
)  # fmt: skip
CATEGORIES = (
    "enrollment", "funding", "business", "safety", "efficacy", "covid19", "operational", "other",
)  # fmt: skip
RESULTS_WINDOW = (2008, 2024)  # completion years of the headline "no results" share
SIZE_LIMIT = 5_000_000

_YEAR = (
    f"case when s.start_year is null then {YEAR_NONE} "
    f"else least(greatest(s.start_year, {YEAR_MIN}), {YEAR_MAX}) end"
)
_SPONSOR = (
    "case when s.lead_sponsor_class in ('INDUSTRY','OTHER','NIH','OTHER_GOV','NETWORK','FED') "
    "then s.lead_sponsor_class else 'UNKNOWN' end"
)

SQL_STUDIES = f"""
select s.area, s.phase_group as phase, {_SPONSOR} as sponsor, {_YEAR} as year,
       count(*) as n,
       count(*) filter (where s.outcome = 'completed') as n_completed,
       count(*) filter (where s.outcome = 'stopped') as n_stopped,
       count(*) filter (where s.outcome = 'active') as n_active,
       count(*) filter (where s.study_type = 'INTERVENTIONAL' and s.is_final) as n_final_i,
       count(*) filter (where s.study_type = 'INTERVENTIONAL' and s.outcome = 'stopped')
           as n_stopped_i
from marts.fct_studies as s
group by 1, 2, 3, 4
"""

SQL_STOPS = f"""
select s.area, s.phase_group as phase, {_SPONSOR} as sponsor, {_YEAR} as year,
       c.category, count(*) as n
from marts.fct_studies as s
inner join marts.stop_reason_category as c using (nct_id)
where s.study_type = 'INTERVENTIONAL' and s.outcome = 'stopped'
group by 1, 2, 3, 4, 5
"""

SQL_RESULTS = f"""
select s.area, s.phase_group as phase, {_SPONSOR} as sponsor, {_YEAR} as year,
       count(*) as n, count(*) filter (where not r.has_results) as n_no_results
from marts.fct_results_reporting as r
inner join marts.fct_studies as s using (nct_id)
where r.completion_year between {RESULTS_WINDOW[0]} and {RESULTS_WINDOW[1]}
 
group by 1, 2, 3, 4
"""

SQL_REGISTRATIONS = """
select to_char(month, 'YYYY-MM') as month, area, n_registered as n
from marts.fct_registrations_monthly
order by 1, 2
"""


def fetch_frames(dsn: str) -> dict[str, pd.DataFrame]:
    """Run the four aggregate queries; every result is already grouped (no row-level data)."""
    import psycopg

    frames = {}
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for name, sql in (
            ("studies", SQL_STUDIES),
            ("stops", SQL_STOPS),
            ("results", SQL_RESULTS),
            ("registrations", SQL_REGISTRATIONS),
        ):
            cur.execute(sql)
            cols = [d.name for d in cur.description]
            frames[name] = pd.DataFrame(cur.fetchall(), columns=cols)
    return frames


def _codes(series: pd.Series, order: list[str]) -> list[int]:
    index = {v: i for i, v in enumerate(order)}
    return [index[v] for v in series]


def cube(df: pd.DataFrame, measures: list[str]) -> dict[str, Any]:
    """Columnar cube: dims (value lists) + integer codes a/p/s, year y and measure columns."""
    df = df.copy()
    df["sponsor"] = df["sponsor"].where(df["sponsor"].isin(SPONSORS), "UNKNOWN")
    areas = sorted(df["area"].dropna().unique(), key=lambda a: (a == "другое", a))
    df = df.dropna(subset=["area"])
    out: dict[str, Any] = {
        "dims": {"area": areas, "phase": list(PHASES), "sponsor": list(SPONSORS)},
        "a": _codes(df["area"], areas),
        "p": _codes(df["phase"], list(PHASES)),
        "s": _codes(df["sponsor"], list(SPONSORS)),
        "y": [int(v) for v in df["year"]],
    }
    for m in measures:
        out[m] = [int(v) for v in df[m]]
    return out


def stop_cube(df: pd.DataFrame) -> dict[str, Any]:
    wide = (
        df.pivot_table(
            index=["area", "phase", "sponsor", "year"],
            columns="category",
            values="n",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=list(CATEGORIES), fill_value=0)
        .reset_index()
    )
    out = cube(wide, list(CATEGORIES))
    out["dims"]["category"] = list(CATEGORIES)
    return out


def registrations_cube(df: pd.DataFrame) -> dict[str, Any]:
    months = sorted(df["month"].unique())
    areas = sorted(df["area"].dropna().unique(), key=lambda a: (a == "другое", a))
    df = df.dropna(subset=["area"])
    return {
        "dims": {"month": months, "area": areas},
        "m": _codes(df["month"], months),
        "a": _codes(df["area"], areas),
        "n": [int(v) for v in df["n"]],
    }


def kpi_payload(findings: dict[str, Any], snapshot_date: str) -> dict[str, Any]:
    """Snapshot date, headline strings (verbatim from findings.json) and the model card."""
    head = findings["headline"]
    risk = findings["risk_model"]
    scorecard_ci = risk["gini_scorecard_test_ci"]
    return {
        "snapshot_date": snapshot_date,
        "headline": head,
        "classifier_caveat": f"классификатор по правилам: {head['classifier_accuracy']}",
        "results_window": list(RESULTS_WINDOW),
        "model": {
            "gini_scorecard": head["gini_scorecard"],
            "gini_scorecard_ci": f"{ru_num(scorecard_ci[0], 2)}–{ru_num(scorecard_ci[1], 2)}",
            "gini_catboost": head["gini_catboost"],
            "gini_leaky": head["gini_leaky"],
            "psi": head["psi"],
            "n_train": risk["n_train"],
            "n_test": risk["n_test"],
            "base_rate_test": ru_pct(risk["base_rate_test"]),
            "iv_values": {k: round(v, 4) for k, v in risk["iv_values"].items()},
            "top_iv_features": risk["top_iv_features"],
            "leak_note": (
                "Если добавить n_sites и enrollment_count, которых при регистрации ещё нет, "
                f"Gini вырастает до {head['gini_leaky']}: это утечка из будущего, а не качество."
            ),
        },
    }


def _dump(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), "utf-8")
    return path


def write_site(
    frames: dict[str, pd.DataFrame],
    findings: dict[str, Any],
    out_dir: Path,
    snapshot_date: str = SNAPSHOT_DATE,
) -> list[Path]:
    """Write site/data/*.json and site/index.html from already aggregated frames."""
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _dump(
            data_dir / "area_year.json",
            cube(
                frames["studies"],
                ["n", "n_completed", "n_stopped", "n_active", "n_final_i", "n_stopped_i"],
            ),
        ),
        _dump(data_dir / "stop_reasons.json", stop_cube(frames["stops"])),
        _dump(data_dir / "results.json", cube(frames["results"], ["n", "n_no_results"])),
        _dump(data_dir / "registrations.json", registrations_cube(frames["registrations"])),
        _dump(data_dir / "kpi.json", kpi_payload(findings, snapshot_date)),
    ]
    index = out_dir / "index.html"
    shutil.copyfile(TEMPLATE, index)
    # GitHub Pages runs Jekyll unless told otherwise; the site is plain static files
    (out_dir / ".nojekyll").write_text("", "utf-8")
    return [*paths, index]


SITE_DIR = project_path("site")


def build_site(dsn: str, out_dir: Path = SITE_DIR) -> list[Path]:
    """Aggregate the marts in PostgreSQL and write the static dashboard into `out_dir`."""
    findings = json.loads(FINDINGS.read_text("utf-8"))
    return write_site(fetch_frames(dsn), findings, out_dir)


def main() -> None:
    from clinical_trials.config import pg_dsn

    for p in build_site(pg_dsn()):
        print(f"{p}  {p.stat().st_size / 1024:.0f} КБ")


if __name__ == "__main__":
    main()
