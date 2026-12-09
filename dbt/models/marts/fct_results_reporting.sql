-- Completed interventional studies: did they report results, how fast, and was it published.
select
    nct_id,
    lead_sponsor_class,
    phase_group,
    area,
    extract(year from completion_date)::int as completion_year,
    has_results,
    results_delay_days,
    has_result_publication
from {{ ref('fct_studies') }}
where study_type = 'INTERVENTIONAL' and outcome = 'completed'
