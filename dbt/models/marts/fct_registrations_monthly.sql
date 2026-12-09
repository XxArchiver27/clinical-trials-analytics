with registrations as (
    select
        area,
        date_trunc('month', study_first_submit_date)::date as month
    from {{ ref('fct_studies') }}
    where study_first_submit_date is not null
)

select
    month,
    area,
    count(*) as n_registered
from registrations
group by month, area
