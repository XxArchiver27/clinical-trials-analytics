select
    nct_id,
    count(*) as n_sites,
    count(distinct country) as n_countries
from {{ ref('stg_locations') }}
group by nct_id
