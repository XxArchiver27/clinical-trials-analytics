select
    nct_id,
    mesh_id,
    term,
    kind
from {{ source('raw', 'condition_mesh') }}
