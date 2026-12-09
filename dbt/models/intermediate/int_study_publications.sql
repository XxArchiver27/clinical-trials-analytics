-- Publications of results (reference type RESULT) and their citations from OpenAlex.
with result_pmids as (
    select distinct
        nct_id,
        pmid
    from {{ ref('stg_references') }}
    where reference_type = 'RESULT' and pmid is not null
)

select
    result_pmids.nct_id,
    true as has_result_publication,
    coalesce(sum(works.cited_by_count), 0) as result_citations
from result_pmids
left join {{ ref('stg_openalex_works') }} as works
    on result_pmids.pmid = works.pmid
group by result_pmids.nct_id
