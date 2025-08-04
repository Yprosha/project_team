CREATE TABLE sandbox.project_vacancies_scoring
(
    project_id Float64,
    vacancy_id Nullable(Float64),
    role Nullable(String),
    date_scoring String,
) ENGINE = MergeTree()
ORDER BY (project_id);
