UV ?= uv
RUN = $(UV) run
MODE ?= full

.PHONY: setup test lint ingest load dbt notebooks dashboard excel datalens all demo up down clean

setup:            ## установить зависимости
	$(UV) sync --all-groups

test:             ## юнит-тесты (без PostgreSQL)
	$(RUN) pytest -q -m "not postgres"

lint:             ## ruff + sqlfluff
	$(RUN) ruff check src tests scripts airflow
	$(RUN) sqlfluff lint dbt/models dbt/tests

ingest:           ## выгрузка ClinicalTrials.gov → Parquet (MODE=full|fixtures)
	$(RUN) python -m clinical_trials.ingest.run --mode $(MODE)

load:             ## загрузить Parquet в PostgreSQL (raw)
	$(RUN) python -m clinical_trials.ingest.load

dbt:              ## построить витрины и прогнать тесты dbt
	eval "$$($(RUN) python -m clinical_trials.pg --env)" && cd dbt && DBT_PROFILES_DIR=. $(RUN) dbt build

notebooks:        ## собрать ноутбуки из notebooks/src и выполнить их
	rm -f reports/findings.json
	$(RUN) python scripts/build_notebooks.py notebooks notebooks/src/*.py
	$(RUN) jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
	$(RUN) pytest -q tests/test_findings.py

dashboard:        ## собрать статический дашборд в site/
	$(RUN) python -m clinical_trials.dashboard.build

datalens:         ## CSV для Yandex DataLens в reports/datalens/
	$(RUN) python -m clinical_trials.reporting.datalens

excel:            ## собрать reports/summary.xlsx
	$(RUN) python -m clinical_trials.reporting.excel

all: ingest load dbt notebooks dashboard excel   ## весь конвейер (MODE=full)

demo:             ## быстрый прогон на фикстурах без ноутбуков
	$(MAKE) ingest load dbt MODE=fixtures

up:               ## PostgreSQL + Airflow в Docker (UI: http://localhost:8080; CTGOV_MODE=fixtures для демо)
	docker compose up -d --build --wait

down:             ## остановить контейнеры (данные в томах сохраняются)
	docker compose down

clean:            ## остановить и удалить тома: базу, выгрузки, Parquet
	docker compose down -v
