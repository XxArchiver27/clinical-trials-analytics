-- One therapeutic area per study: the matched top-level MeSH category with the lowest priority.
with matched as (
    select
        mesh.nct_id,
        area.area,
        area.priority
    from {{ ref('stg_condition_mesh') }} as mesh
    inner join {{ ref('mesh_area') }} as area
        on mesh.term = area.mesh_term
),

ranked as (
    select
        nct_id,
        area,
        row_number() over (partition by nct_id order by priority) as area_rank
    from matched
)

select
    studies.nct_id,
    coalesce(ranked.area, 'другое') as area
from {{ ref('stg_studies') }} as studies
left join ranked
    on studies.nct_id = ranked.nct_id and ranked.area_rank = 1
