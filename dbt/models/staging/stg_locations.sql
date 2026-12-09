select
    nct_id,
    country
from {{ source('raw', 'locations') }}
