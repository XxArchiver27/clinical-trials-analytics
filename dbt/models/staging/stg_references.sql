select
    nct_id,
    pmid,
    reference_type
from {{ source('raw', 'references') }}
