# Airflow 3.1.8 on Python 3.12. The project (pandas, dbt, CatBoost, ...) is installed into its
# own virtualenv from uv.lock (runtime dependencies + dbt, no notebook/lint tooling), so its pins never collide with Airflow's constraint set;
# DAG tasks call /opt/venv/bin/python and /opt/venv/bin/dbt through BashOperator.
FROM apache/airflow:3.1.8-python3.12

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

USER root
RUN mkdir -p /opt/project /opt/venv && chown airflow:root /opt/project /opt/venv
USER airflow

# pytest for the DAG structure test, installed against Airflow's own constraints
RUN pip install --no-cache-dir pytest \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-3.1.8/constraints-3.12.txt"

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /opt/project
# 1) third-party dependencies (cached until pyproject.toml / uv.lock change)
COPY --chown=airflow:root pyproject.toml uv.lock ./
RUN UV_PYTHON="$(command -v python)" uv sync --frozen --no-dev --group dbt --no-install-project
# 2) the project itself (editable: config.PROJECT_ROOT must resolve to /opt/project)
COPY --chown=airflow:root src ./src
COPY --chown=airflow:root dbt ./dbt
COPY --chown=airflow:root data/fixtures ./data/fixtures
COPY --chown=airflow:root reports/findings.json ./reports/findings.json
RUN UV_PYTHON="$(command -v python)" uv sync --frozen --no-dev --group dbt \
    && mkdir -p data/raw data/parquet site dbt/target dbt/logs

COPY --chown=airflow:root airflow/dags /opt/airflow/dags
COPY --chown=airflow:root tests/test_dag.py /opt/airflow/tests/test_dag.py

ENV CTGOV_PYTHON=/opt/venv/bin/python \
    CTGOV_PROJECT_DIR=/opt/project \
    AIRFLOW__CORE__LOAD_EXAMPLES=False
WORKDIR /opt/airflow
