"""Weekly refresh of the ClinicalTrials.gov analytics pipeline.

Every task is a thin BashOperator over an existing entry point of the project package,
which lives in its own virtualenv (CTGOV_PYTHON, default /opt/venv/bin/python) so that the
project's pins never collide with Airflow's constraints. `CTGOV_MODE=fixtures` swaps the
registry download for the bundled sample data (used by CI); any other value means `full`.

    download_increment >> flatten_and_load >> dbt_build >> classify_stop_reasons
        >> build_dashboard_data
"""

from __future__ import annotations

import os
from pathlib import Path

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG

PY = os.environ.get("CTGOV_PYTHON", "/opt/venv/bin/python")
DBT = str(Path(PY).with_name("dbt"))
PROJECT_DIR = os.environ.get("CTGOV_PROJECT_DIR", "/opt/project")

# Each run keeps its raw/parquet files under its own date; the dashboard shows the same date.
_RUN_DATE = "{{ (logical_date or dag_run.run_after) | ds }}"
_STRICT = f'set -euo pipefail\nexport SNAPSHOT_DATE="{_RUN_DATE}"\ncd {PROJECT_DIR}\n'

# `prev_data_interval_end_success` is None on the first run: then no --since, i.e. a full pull.
# Later runs download only studies updated since then and merge them into raw.* by nct_id
# (ingest.run falls back to a full load if raw.studies is empty).
_SINCE = "{{ (prev_data_interval_end_success | ds) if prev_data_interval_end_success else '' }}"

DOWNLOAD = (
    _STRICT
    + f"""\
if [ "${{CTGOV_MODE:-full}}" = "fixtures" ]; then
  echo "CTGOV_MODE=fixtures: nothing to download"
  exit 0
fi
SINCE="{_SINCE}"
if [ -n "$SINCE" ]; then
  {PY} -m clinical_trials.ingest.run --mode full --download-only --since "$SINCE"
else
  {PY} -m clinical_trials.ingest.run --mode full --download-only
fi
"""
)

FLATTEN_AND_LOAD = (
    _STRICT
    + f"""\
if [ "${{CTGOV_MODE:-full}}" = "fixtures" ]; then
  {PY} -m clinical_trials.ingest.run --mode fixtures
else
  {PY} -m clinical_trials.ingest.run --mode full --skip-download
fi
"""
)

DBT_BUILD = _STRICT + f"cd dbt\nDBT_PROFILES_DIR=. {DBT} build\n"
CLASSIFY = _STRICT + f"{PY} -m clinical_trials.text.why_stopped\n"
DASHBOARD = _STRICT + f"{PY} -m clinical_trials.dashboard.build\n"

with DAG(
    dag_id="ctgov_weekly",
    schedule="@weekly",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    tags=["clinical-trials"],
    doc_md=__doc__,
) as dag:
    download_increment = BashOperator(task_id="download_increment", bash_command=DOWNLOAD)
    flatten_and_load = BashOperator(task_id="flatten_and_load", bash_command=FLATTEN_AND_LOAD)
    dbt_build = BashOperator(task_id="dbt_build", bash_command=DBT_BUILD)
    classify_stop_reasons = BashOperator(task_id="classify_stop_reasons", bash_command=CLASSIFY)
    build_dashboard_data = BashOperator(task_id="build_dashboard_data", bash_command=DASHBOARD)

    (
        download_increment
        >> flatten_and_load
        >> dbt_build
        >> classify_stop_reasons
        >> build_dashboard_data
    )
