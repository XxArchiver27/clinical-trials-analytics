select
    pmid,
    openalex_id,
    publication_year,
    cited_by_count,
    work_type
from {{ source('raw', 'openalex_works') }}
