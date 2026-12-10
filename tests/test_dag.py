"""Structure of the Airflow DAG `ctgov_weekly`.

The AST test runs everywhere; the DagBag test needs Airflow, which is installed only in the
Docker image (CI runs it with `docker compose exec airflow pytest`) and is skipped otherwise.
"""

from __future__ import annotations

import ast
import itertools
import os
from pathlib import Path

import pytest

DAG_ID = "ctgov_weekly"
TASK_ORDER = [
    "download_increment",
    "flatten_and_load",
    "dbt_build",
    "classify_stop_reasons",
    "build_dashboard_data",
]


def _dags_dir() -> Path:
    repo = Path(__file__).resolve().parents[1] / "airflow" / "dags"
    if repo.exists():
        return repo
    return Path(os.environ.get("AIRFLOW_HOME", "/opt/airflow")) / "dags"  # inside the image


def test_dag_source_declares_schedule_and_tasks():
    tree = ast.parse((_dags_dir() / "ctgov_weekly.py").read_text("utf-8"))
    kwargs: dict[str, object] = {}
    task_ids: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if isinstance(kw.value, ast.Constant):
                if kw.arg == "task_id":
                    task_ids.append(kw.value.value)
                elif kw.arg in {"dag_id", "schedule", "catchup"}:
                    kwargs[kw.arg] = kw.value.value
    assert kwargs == {"dag_id": DAG_ID, "schedule": "@weekly", "catchup": False}
    assert task_ids == TASK_ORDER


def test_dag_structure():
    pytest.importorskip("airflow")
    try:
        from airflow.dag_processing.dagbag import DagBag
    except ImportError:  # Airflow < 3.1
        from airflow.models import DagBag

    bag = DagBag(dag_folder=str(_dags_dir()), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.get_dag(DAG_ID)
    assert dag is not None
    assert dag.catchup is False
    assert set(dag.task_ids) == set(TASK_ORDER)
    for upstream, downstream in itertools.pairwise(TASK_ORDER):
        assert dag.get_task(upstream).downstream_task_ids == {downstream}
    assert dag.get_task(TASK_ORDER[-1]).downstream_task_ids == set()
