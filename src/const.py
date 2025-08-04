TS_NODASH = "2023-10-01"

BATCH_PROCESSING_SIZE = 10

STUDENTS_TABLE_NAME = "inference_students_feats"

SCHEME = "sandbox"

STUDENTS_INFERENCE_ORDER_COLUMNS = [
    "user_id",
    "project_id",
    "vacancy_id",
    "date_created",
    "position",
    "disciplines",
    "additionally",
    "date_work_start",
    "date_created_wo_hours",
]

STUDENTS_FEATS = [
    "leader_id",
    "cnt_appl",
    "cnt_appl_this_type_of_prj",
    "cnt_projects",
    "cnt_projects_this_type",
    "cnt_overlap_projects_lang",
    "cnt_overlap_this_type_projects_lang",
    "cnt_overlap_projects_skills",
    "cnt_overlap_this_type_projects_skills",
    "cosine_sim_lang",
    "cosine_sim_this_type_projects_lang",
    "cosine_sim_skills",
    "cosine_sim_this_type_projects_skills",
    "euclidean_dist_projects_competencies",
    "euclidean_dist_this_type_projects_competencies",
    "euclidean_dist_projects_target",
    "euclidean_dist_this_type_projects_target",
    "euclidean_dist_projects_annotation",
    "euclidean_dist_this_type_projects_annotation",
    "euclidean_dist_projects_result_exp",
    "euclidean_dist_this_type_projects_result_exp",
    "euclidean_dist_projects_resource",
    "euclidean_dist_this_type_projects_resource",
    "euclidean_dist_projects_vacancies",
    "euclidean_dist_this_type_projects_vacancies",
]

STUDENTS_CAT_FEATS = ["leader_id"]


LEADERS_FEATS = [
    "cnt_proj",
    "cnt_proj_this_type_of_prj",
    "avg_participants_cnt",
    "avg_applications_cnt",
    "avg_conversion",
    "euclidean_dist_projects_competencies",
    "euclidean_dist_this_type_projects_competencies",
    "euclidean_dist_projects_annotation",
    "euclidean_dist_this_type_projects_annotation",
    "euclidean_dist_projects_result_exp",
    "euclidean_dist_this_type_projects_result_exp",
    "euclidean_dist_projects_resource",
    "euclidean_dist_this_type_projects_resource",
    "euclidean_dist_projects_target",
    "euclidean_dist_this_type_projects_target"
]

LEADERS_TABLE_NAME = "inference_leaders_feats"
