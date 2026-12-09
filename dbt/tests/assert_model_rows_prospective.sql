-- Every modelled study is interventional, final and registered no later than its start month.
select features.nct_id
from {{ ref('model_features') }} as features
inner join {{ ref('fct_studies') }} as studies
    on features.nct_id = studies.nct_id
where
    studies.study_type != 'INTERVENTIONAL'
    or not studies.is_final
    or not studies.is_prospective
    or features.target != case studies.overall_status when 'COMPLETED' then 0 else 1 end
