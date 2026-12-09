-- Recompute the prior-study count by brute force on a deterministic sample and compare it with
-- the window-function result. Sample: ~1 study in 500 plus every study of ~1 sponsor in 1000.
-- The brute-force count is a join + aggregate, not a per-row correlated subquery.
with sample as (
    select
        nct_id,
        lead_sponsor_name,
        study_first_submit_date
    from {{ ref('stg_studies') }}
    where
        lead_sponsor_name is not null
        and study_first_submit_date is not null
        and (
            abs(hashtext(nct_id)) % 500 = 0
            or abs(hashtext(lead_sponsor_name)) % 1000 = 0
        )
),

expected as (
    select
        sample.nct_id,
        count(earlier.nct_id) as n_earlier
    from sample
    left join {{ ref('stg_studies') }} as earlier
        on
            sample.lead_sponsor_name = earlier.lead_sponsor_name
            and sample.study_first_submit_date > earlier.study_first_submit_date
    group by sample.nct_id
)

select
    expected.nct_id,
    history.sponsor_prior_studies,
    expected.n_earlier
from expected
inner join {{ ref('int_sponsor_history') }} as history
    on expected.nct_id = history.nct_id
where history.sponsor_prior_studies != expected.n_earlier
