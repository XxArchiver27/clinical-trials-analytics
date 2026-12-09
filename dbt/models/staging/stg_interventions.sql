select
    nct_id,
    intervention_type
from {{ source('raw', 'interventions') }}
