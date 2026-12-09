# Срез реестра ClinicalTrials.gov

## Факты

- Дата среза: **2026-12-09** (`config.SNAPSHOT_DATE`, по умолчанию `2026-12-09`, переопределяется переменной окружения `SNAPSHOT_DATE`).
- Версия API ClinicalTrials.gov: 2.0.5; отметка времени данных взята из официального bulk-архива.
- Источник: официальный bulk-архив `ctg-studies.json.zip` (615 411 файлов исследований), импортирован командой `python -m clinical_trials.ingest.bulk`. Причина: API доступен только из браузера в окружении автора, поэтому постраничная выгрузка там не работает.
- Инкрементальный путь через API (`run --mode full --since`) сохранён для обновлений.
- Публикации: 141 260 PMID с типом RESULT отправлены в OpenAlex, найдены все; в `raw.openalex_works` 140 992 строки (разные PMID могут указывать на одну работу).

## Размеры таблиц

Слой `raw`:

| Таблица | Строк |
|---|---|
| `raw.studies` | 615 411 |
| `raw.conditions` | 1 110 135 |
| `raw.condition_mesh` | 4 453 793 |
| `raw.interventions` | 1 041 452 |
| `raw.locations` | 3 577 410 |
| `raw.references` | 1 164 962 |
| `raw.openalex_works` | 140 992 |

Слой `marts`:

| Витрина | Строк |
|---|---|
| `marts.fct_studies` | 615 411 |
| `marts.model_features` | 172 155 |
| `marts.fct_stop_reasons` | 46 355 |
| `marts.fct_area_year` | 15 214 |
| `marts.fct_results_reporting` | 264 269 |
| `marts.fct_registrations_monthly` | 6 285 |

Контрольная проверка: исследований со статусом `TERMINATED` -- **34 938** (`raw.studies`). `dbt build` на срезе проходит. Замеры производительности: [performance.md](performance.md).

## Как воспроизвести

```bash
# 1. Скачать ctg-studies.json.zip со страницы загрузки ClinicalTrials.gov (в браузере)
#    и импортировать архив в страницы data/raw/ctgov/2026-12-09
uv run python -m clinical_trials.ingest.bulk /путь/к/ctg-studies.json.zip

#    Вариант без архива -- прямая выгрузка через API (если он доступен):
#    uv run python -m clinical_trials.ingest.run --mode full --download-only
#    Обновление поверх существующего среза:
#    uv run python -m clinical_trials.ingest.run --mode full --since 2026-12-09

# 2. Развернуть в Parquet и загрузить в PostgreSQL, не скачивая заново
#    (подтягивает и публикации из OpenAlex)
echo 'OPENALEX_API_KEY=...' >> .env      # ключ OpenAlex в .env
uv run python -m clinical_trials.ingest.run --mode full --skip-download

# 3. Построить витрины и прогнать тесты dbt
make dbt
```

Примечание: `--mode full --skip-download` и `pytest -m postgres` перезаписывают `raw.*`; запускать их на полном срезе нужно только осознанно.

Каталог данных PostgreSQL: `data/pgdata`; если путь к репозиторию содержит пробелы, pgserver не может с ним работать, поэтому данные лежат в `~/.local/share/clinical-trials-analytics/pgdata`. Переменные подключения: `eval "$(uv run python -m clinical_trials.pg --env)"`.
