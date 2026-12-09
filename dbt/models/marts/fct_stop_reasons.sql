-- Free-text reasons of stopped studies; the category is added later by the Python step.
select
    nct_id,
    why_stopped
from {{ ref('fct_studies') }}
where outcome = 'stopped' and why_stopped is not null
