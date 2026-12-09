select
    nct_id,
    condition
from {{ source('raw', 'conditions') }}
