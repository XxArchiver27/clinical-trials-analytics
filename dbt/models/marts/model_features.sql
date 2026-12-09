-- Risk-model population and registration-time features only: no post-registration information.
select
    studies.nct_id,
    studies.start_year,
    case studies.overall_status when 'COMPLETED' then 0 else 1 end as target,
    studies.phase_group,
    studies.lead_sponsor_class,
    history.sponsor_prior_studies,
    studies.area,
    counts.intervention_types,
    studies.allocation,
    studies.masking,
    studies.primary_purpose,
    extract(year from studies.study_first_submit_date)::int as registration_year,
    counts.n_conditions,
    counts.n_interventions
from {{ ref('fct_studies') }} as studies
inner join {{ ref('int_sponsor_history') }} as history
    on studies.nct_id = history.nct_id
inner join {{ ref('int_study_counts') }} as counts
    on studies.nct_id = counts.nct_id
where
    studies.study_type = 'INTERVENTIONAL'
    and studies.is_final
    and studies.is_prospective
