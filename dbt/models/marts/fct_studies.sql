{{
    config(
        indexes=[
            {'columns': ['area', 'start_year']},
            {'columns': ['lead_sponsor_class', 'outcome']}
        ]
    )
}}

-- One row per study: registry fields plus derived analytical attributes.
select
    studies.*,
    case studies.overall_status
        when 'COMPLETED' then 'completed'
        when 'TERMINATED' then 'stopped'
        when 'WITHDRAWN' then 'stopped'
        when 'RECRUITING' then 'active'
        when 'NOT_YET_RECRUITING' then 'active'
        when 'ACTIVE_NOT_RECRUITING' then 'active'
        when 'ENROLLING_BY_INVITATION' then 'active'
        when 'SUSPENDED' then 'active'
        else 'other'
    end as outcome,
    studies.overall_status in ('COMPLETED', 'TERMINATED', 'WITHDRAWN') as is_final,
    extract(year from studies.start_date)::int as start_year,
    area.area,
    case studies.phases
        when 'EARLY_PHASE1' then 'early_phase1'
        when 'PHASE1' then 'phase1'
        when 'PHASE1|PHASE2' then 'phase1_2'
        when 'PHASE2' then 'phase2'
        when 'PHASE2|PHASE3' then 'phase2_3'
        when 'PHASE3' then 'phase3'
        when 'PHASE4' then 'phase4'
        else 'na'
    end as phase_group,
    coalesce(sites.n_sites, 0) as n_sites,
    coalesce(sites.n_countries, 0) as n_countries,
    coalesce(
        date_trunc('month', studies.study_first_submit_date)
        <= date_trunc('month', studies.start_date),
        false
    ) as is_prospective,
    case
        when studies.start_date_precision = 'year' or studies.completion_date_precision = 'year'
            then null
        else studies.completion_date - studies.start_date
    end as duration_days,
    studies.results_first_post_date - studies.primary_completion_date as results_delay_days,
    coalesce(publications.has_result_publication, false) as has_result_publication,
    coalesce(publications.result_citations, 0) as result_citations
from {{ ref('stg_studies') }} as studies
inner join {{ ref('int_study_area') }} as area
    on studies.nct_id = area.nct_id
left join {{ ref('int_study_sites') }} as sites
    on studies.nct_id = sites.nct_id
left join {{ ref('int_study_publications') }} as publications
    on studies.nct_id = publications.nct_id
