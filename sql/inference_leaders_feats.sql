
CREATE TABLE sandbox.inference_leaders_feats
(
    user_id Float64,
    project_id Float64,
    vacancy_id Int64,
    cnt_proj Nullable(Int64),
    cnt_proj_this_type_of_prj Nullable(Int64),
    avg_participants_cnt Nullable(Float64),
    avg_applications_cnt Nullable(Float64),
    avg_conversion Nullable(Float64),
    euclidean_dist_projects_competencies Nullable(Float64),
    euclidean_dist_this_type_projects_competencies Nullable(Float64),
    euclidean_dist_projects_annotation Nullable(Float64),
    euclidean_dist_this_type_projects_annotation Nullable(Float64),
    euclidean_dist_projects_result_exp Nullable(Float64),
    euclidean_dist_this_type_projects_result_exp Nullable(Float64),
    euclidean_dist_projects_resource Nullable(Float64),
    euclidean_dist_this_type_projects_resource Nullable(Float64),
    euclidean_dist_projects_target Nullable(Float64),
    euclidean_dist_this_type_projects_target Nullable(Float64),
    target Int64,
    date_scoring String
) ENGINE = MergeTree()
ORDER BY (user_id, vacancy_id);