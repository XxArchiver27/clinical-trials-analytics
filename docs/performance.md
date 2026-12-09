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

Срез 2026-12-09, `marts.fct_studies`: 615 411 строк, таблица 226 MB, вместе с индексами `pg_total_relation_size` = 246 079 488 байт (235 MB). Локальный PostgreSQL (pgserver), `shared_buffers = 128MB`, `work_mem = 4MB`, `max_parallel_workers_per_gather = 2`.

Методика: `EXPLAIN (ANALYZE, BUFFERS)`, перед каждым вариантом `ANALYZE marts.fct_studies`, каждый вариант запущен 3 раза, в таблице медиана Execution Time. «Без индексов» -- оба индекса временно удалены; «с индексами» -- пересозданы с теми же именами и определениями, что в `pg_indexes` после `dbt build` (`b85faa53...` на `(area, start_year)`, `9d66b7f6...` на `(lead_sponsor_class, outcome)`), так что следующий `dbt build` их не затрагивает.

| Запрос | Без индексов, мс | С индексами, мс | Ускорение |
|---|---|---|---|
| 1. area = 'онкология' и start_year >= 2015, группировка по годам (запрос выше) | 32,3 (31,1 / 32,8 / 32,3) | 12,4 (12,5 / 12,4 / 12,4) | 2,6x |
| 2. `lead_sponsor_class = 'INDUSTRY' and outcome = 'stopped'`, count(*) | 29,4 (29,4 / 29,4 / 29,7) | 0,63 (0,66 / 0,63 / 0,63) | 47x |

Запрос 2:

```sql
select lead_sponsor_class, count(*)
from marts.fct_studies
where lead_sponsor_class = 'INDUSTRY' and outcome = 'stopped'
group by 1;
```

Ключевые строки планов:

- Запрос 1, без индексов: `Parallel Seq Scan on fct_studies`, `Filter: ((start_year >= 2015) AND (area = 'онкология'::text))`, `Rows Removed by Filter: 182802`, `Buffers: shared hit=9258 read=19670` (на воркер).
- Запрос 1, с индексами: `Parallel Bitmap Heap Scan on fct_studies` поверх `Bitmap Index Scan on b85faa53...` (`Index Cond: (area = 'онкология') AND (start_year >= 2015)`, 67 005 строк), `Buffers: shared hit=15615`.
- Запрос 2, без индексов: `Parallel Seq Scan on fct_studies`, `Filter: lead_sponsor_class = 'INDUSTRY' AND outcome = 'stopped'`, `Buffers: shared hit=9546 read=19382`.
- Запрос 2, с индексами: `Index Only Scan using "9d66b7f6..."`, `Heap Fetches: 3`, `Buffers: shared hit=19`.

Замечание по измерению: первая серия «с индексами» для запроса 1 шла сразу после создания индекса и дала 62,9 / 40,7 / 12,2 мс (холодный кэш, медиана 40,7 мс); в таблице приведена повторная серия на прогретом кэше (12,4 мс). В серии «без индексов» часть страниц читалась как `read` (мимо shared_buffers, скорее всего из кэша ОС: время сканирования 226 MB ~30 мс).

Вывод: для запроса 2 индекс превращает полный проход по 226 MB в чтение 19 страниц (index-only scan покрывает оба столбца), выигрыш на порядок и больше; для запроса 1 выигрыш всего ~2,6x, потому что условие выбирает ~11% таблицы (67 тыс. строк разбросаны по ~6,9 тыс. страниц), а вся таблица помещается в память, поэтому последовательное параллельное чтение и так занимает лишь ~30 мс и абсолютная разница невелика.
