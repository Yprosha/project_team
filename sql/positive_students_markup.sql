CREATE TABLE sandbox.positive_students_markup
(
    user_id Float64,
    project_id Float64,
    vacancy_id Int64,
    position Nullable(String),
    date_created String,
    disciplines Array(String),
    additionally Array(String),
    date_work_start Nullable(String)
) ENGINE = MergeTree()
ORDER BY (user_id, vacancy_id);