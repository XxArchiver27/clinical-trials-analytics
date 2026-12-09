-- Studies of the same lead sponsor registered strictly earlier (ties on the date do not count).
-- rank() gives 1 + the number of rows with a smaller submit date, hence the minus one.
select
    nct_id,
    case
        when lead_sponsor_name is not null and study_first_submit_date is not null
            then
                rank() over (
                    partition by lead_sponsor_name
                    order by study_first_submit_date
                ) - 1
    end as sponsor_prior_studies
from {{ ref('stg_studies') }}
