select
    area,
    start_year,
    phase_group,
    lead_sponsor_class,
    count(*) as n_studies,
    count(*) filter (where outcome = 'stopped') as n_stopped,
    count(*) filter (where outcome = 'completed') as n_completed
from {{ ref('fct_studies') }}
where start_year is not null
group by area, start_year, phase_group, lead_sponsor_class
