-- model_features must not expose anything that is only known after registration.
select column_name
from information_schema.columns
where
    table_schema = '{{ ref("model_features").schema }}'
    and table_name = 'model_features'
    and column_name in (
        'enrollment_count', 'n_sites', 'n_countries', 'n_collaborators',
        'duration_days', 'has_results', 'completion_date', 'primary_completion_date'
    )
