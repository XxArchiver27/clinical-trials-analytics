# Производительность витрин

Типичный запрос дашборда: число исследований и доля остановленных по областям и годам старта.

```sql
select
    area,
    start_year,
    count(*) as n_studies,
    count(*) filter (where outcome = 'stopped') as n_stopped
from marts.fct_studies
where area = 'онкология' and start_year >= 2015
group by area, start_year
order by start_year;
```

## Индексы на `marts.fct_studies`

Заданы в `dbt/models/marts/fct_studies.sql` через `config(indexes=[...])`:

```sql
create index on marts.fct_studies (area, start_year);
create index on marts.fct_studies (lead_sponsor_class, outcome);
```

## EXPLAIN ANALYZE на полном срезе

Заполняется в задаче 7: план и время запроса до и после создания индексов.
