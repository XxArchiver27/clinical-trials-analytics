-- Recompute the prior-study count by brute force and compare it with the window-function result.
select
    studies.nct_id,
    history.sponsor_prior_studies
from {{ ref('stg_studies') }} as studies
inner join {{ ref('int_sponsor_history') }} as history
    on studies.nct_id = history.nct_id
where
    studies.lead_sponsor_name is not null
    and studies.study_first_submit_date is not null
    and history.sponsor_prior_studies != (
        select count(*)
        from {{ ref('stg_studies') }} as earlier
        where
            earlier.lead_sponsor_name = studies.lead_sponsor_name
            and earlier.study_first_submit_date < studies.study_first_submit_date
    )
