-- Registration-time description of the study: number of conditions and interventions, intervention mix.
with conditions as (
    select
        nct_id,
        count(*) as n_conditions
    from {{ ref('stg_conditions') }}
    group by nct_id
),

interventions as (
    select
        nct_id,
        count(*) as n_interventions,
        string_agg(distinct intervention_type, '|' order by intervention_type) as intervention_types
    from {{ ref('stg_interventions') }}
    group by nct_id
)

select
    studies.nct_id,
    coalesce(conditions.n_conditions, 0) as n_conditions,
    coalesce(interventions.n_interventions, 0) as n_interventions,
    coalesce(interventions.intervention_types, 'NONE') as intervention_types
from {{ ref('stg_studies') }} as studies
left join conditions
    on studies.nct_id = conditions.nct_id
left join interventions
    on studies.nct_id = interventions.nct_id
