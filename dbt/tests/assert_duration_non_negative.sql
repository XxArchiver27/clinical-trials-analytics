select
    nct_id,
    duration_days
from {{ ref('fct_studies') }}
where duration_days < 0
