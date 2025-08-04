import sys
import os
import logging
import json
import ast
import warnings
import pandas as pd
from pandas.tseries.offsets import DateOffset
from pandas.errors import SettingWithCopyWarning
import numpy as np
import spacy
from spacy.matcher import PhraseMatcher
from skillNer.general_params import SKILL_DB
from skillNer.skill_extractor_class import SkillExtractor
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from calculate_students_feats import (
    combine_skills,
    calculate_vac_embeddings_feats,
    calculate_embeddings_feats,
    calculate_overlap_languages,
    calculate_overlap_skills,
    calculate_overlap_languages_2,
    calculate_overlap_skills_2,
)
from const import STUDENTS_FEATS, STUDENTS_INFERENCE_ORDER_COLUMNS, TS_NODASH, BATCH_PROCESSING_SIZE, STUDENTS_TABLE_NAME, SCHEME
from utils import DataLoaderClickHouse
from settings import ClickHouseSettings

warnings.simplefilter(action='ignore', category=(SettingWithCopyWarning, FutureWarning))

logging.getLogger().setLevel(logging.INFO)

project_path = os.path.abspath(os.path.join(os.path.dirname('__file__'), '.'))
src_path = os.path.join(project_path, 'src')
sys.path.append(src_path)

nlp = spacy.load("en_core_web_lg")
skill_extractor = SkillExtractor(nlp, SKILL_DB, PhraseMatcher)

ch_settings = ClickHouseSettings()
dataloader = DataLoaderClickHouse("10.120.1.11", "dgkomarov", "fIJJ1wzHqGUo6L84F")


def read_tables():
    """
    Читает таблицы для создания признаков
    """
    students_appl_path = os.path.join(project_path, 'data/markup', 'positive_students_markup.csv')
    students_appl = pd.read_csv(students_appl_path)

    projects_path = os.path.join(project_path, 'data/other', 'projects.csv')
    projects = pd.read_csv(projects_path)

    projects_year_info_path = os.path.join(project_path, 'data/other', 'projects_year_info.csv')
    projects_year_info = pd.read_csv(projects_year_info_path)

    projects_gitlab_path = os.path.join(project_path, 'data/other', 'projects_gitlab.csv')
    projects_gitlab = pd.read_csv(projects_gitlab_path)

    positive_leaders_markup_path = os.path.join(project_path, 'data/markup', 'positive_leaders_markup.csv')
    positive_leaders_markup = pd.read_csv(positive_leaders_markup_path)

    return students_appl, projects, projects_year_info, projects_gitlab, positive_leaders_markup


def collect_features(students, students_appl, active_vacancies):
    """
    Собирает признаки по студентам и записывает в ClickHouse
    """
    _, projects, projects_year_info, projects_gitlab, positive_leaders_markup = read_tables()

    scoring_rows = active_vacancies.merge(students, how="cross")
    scoring_rows = scoring_rows[STUDENTS_INFERENCE_ORDER_COLUMNS]

    students_appl = students_appl[STUDENTS_INFERENCE_ORDER_COLUMNS]
    students_appl = students_appl[students_appl['date_created_wo_hours'] < TS_NODASH].reset_index(drop=True)

    students_appl['target'] = 1
    scoring_rows['target'] = 0

    dataframe = pd.concat([students_appl, scoring_rows], axis=0).reset_index(drop=True)

    logging.info(len(dataframe[dataframe['date_created_wo_hours'] == TS_NODASH].vacancy_id.unique()))

    projects_year_info["date_created"] = projects_year_info["date_created"].astype("datetime64[ns]")
    projects_year_info["date_finish"] = projects_year_info["date_finish"].astype("datetime64[ns]")

    dataframe = dataframe.merge(
        projects_year_info[["project_id", "competency", "date_created", "date_finish"]],
        on=["project_id"],
        how="left"
    )

    dataframe['date_created_for_filter'] = dataframe['date_created_wo_hours'] + DateOffset(months=1)
    dataframe = dataframe[
        (dataframe["date_created_for_filter"] >= dataframe["date_created_y"]) & (dataframe["date_created_for_filter"] <= dataframe["date_finish"])
    ]
    dataframe.drop(["date_created_for_filter"], axis=1, inplace=True)

    logging.info("Расчет признака 1")
    dataframe = dataframe.sort_values(by=['user_id', 'date_created_wo_hours'])
    dataframe['cnt_appl'] = dataframe.groupby('user_id')['target'].cumsum()
    dataframe['cnt_appl'] = dataframe['cnt_appl'] - dataframe['target']
    dataframe['cnt_appl'] = dataframe.groupby(['user_id', 'date_created_wo_hours'])['cnt_appl'].transform('min')

    logging.info("Расчет признака 2")
    dataframe = dataframe.merge(
        projects[["id", "type"]],
        left_on=["project_id"],
        right_on=["id"],
        how="left"
    )
    dataframe["type"] = dataframe["type"].fillna("Неизвестно")
    dataframe.rename(
        {
            "date_created_x": "date_appl_created",
            "date_created_y": "date_proj_created",
            "date_finish": "date_proj_finish",
        },
        axis=1,
        inplace=True
    )

    dataframe = dataframe.sort_values(by=['user_id', 'type', 'date_created_wo_hours'])
    dataframe['cumsum'] = dataframe.groupby(['user_id', 'type'])['target'].cumsum()
    dataframe['cnt_appl_this_type_of_prj'] = dataframe.groupby(['user_id', 'type'])['cumsum'].shift()
    dataframe['cnt_appl_this_type_of_prj'].fillna(0, inplace=True)
    dataframe['cnt_appl_this_type_of_prj'] = dataframe.groupby(['user_id', 'type', 'date_created_wo_hours'])['cnt_appl_this_type_of_prj'].transform('min')
    dataframe.drop(columns=['cumsum'], inplace=True)
    dataframe["cnt_appl_this_type_of_prj"] = dataframe["cnt_appl_this_type_of_prj"].astype(int)

    logging.info("Расчет признака 3")
    dataframe["is_participant"] = np.where((dataframe["target"] == 1) & (~dataframe["date_work_start"].isna()), 1, 0)
    dataframe = dataframe.sort_values(by=['user_id', 'date_created_wo_hours'])
    dataframe['cnt_projects'] = dataframe.groupby('user_id')['is_participant'].cumsum()
    dataframe['cnt_projects'] = dataframe['cnt_projects'] - dataframe['is_participant']
    dataframe['cnt_projects'] = dataframe.groupby(['user_id', 'date_created_wo_hours'])['cnt_projects'].transform('min')

    logging.info("Расчет признака 4")
    dataframe = dataframe.sort_values(by=['user_id', 'type', 'date_created_wo_hours'])
    dataframe['cumsum'] = dataframe.groupby(['user_id', 'type'])['is_participant'].cumsum()
    dataframe['cnt_projects_this_type'] = dataframe.groupby(['user_id', 'type'])['cumsum'].shift()
    dataframe['cnt_projects_this_type'].fillna(0, inplace=True)
    dataframe['cnt_projects_this_type'] = dataframe.groupby(['user_id', 'type', 'date_created_wo_hours'])['cnt_projects_this_type'].transform('min')
    dataframe.drop(columns=['cumsum'], inplace=True)
    dataframe["cnt_projects_this_type"] = dataframe["cnt_projects_this_type"].astype(int)

    logging.info("Расчет признаков 5 и 6")
    dataframe = calculate_vac_embeddings_feats(
        dataframe,
        project_path,
        "vacancies_emb.csv",
        "vacancies_emb"
    )

    logging.info("Расчет признаков 7 и 8")
    dataframe = calculate_embeddings_feats(
        dataframe,
        project_path,
        "projects_competencies_emb_rubert_base_trained.csv",
        "competencies_emb"
    )

    logging.info("Расчет признаков 9 и 10")
    dataframe = calculate_embeddings_feats(
        dataframe,
        project_path,
        "projects_target_emb_rubert_base_trained.csv",
        "target_emb"
    )

    logging.info("Расчет признаков 11 и 12")
    dataframe = calculate_embeddings_feats(
        dataframe,
        project_path,
        "projects_annotation_emb_rubert_base_trained.csv",
        "annotation_emb"
    )

    logging.info("Расчет признаков 13 и 14")
    dataframe = calculate_embeddings_feats(
        dataframe,
        project_path,
        "projects_result_exp_emb_rubert_base_trained.csv",
        "result_exp_emb"
    )

    logging.info("Расчет признаков 15 и 16")
    dataframe = calculate_embeddings_feats(
        dataframe,
        project_path,
        "projects_resource_emb_rubert_base_trained.csv",
        "resource_emb"
    )

    logging.info("Расчет признаков 17 и 18")
    projects_gitlab["language"] = projects_gitlab["language"].apply(lambda x: '{}' if x is np.nan else x)
    projects_gitlab["language"] = projects_gitlab["language"].apply(lambda x: json.loads(x))

    projects_gitlab_grouped = projects_gitlab.groupby("project_id")["language"].apply(combine_skills).reset_index(name="all_languages")

    dataframe = dataframe.merge(
        projects_gitlab_grouped,
        on=["project_id"],
        how="left"
    )

    dataframe["all_languages"] = dataframe["all_languages"].apply(lambda x: [] if x is np.NaN else x)

    dataframe = calculate_overlap_languages(dataframe)

    logging.info("Расчет признаков 19 и 20")
    dataframe["disciplines"] = dataframe["disciplines"].apply(lambda x: "[]" if x is np.nan else x)
    dataframe["additionally"] = dataframe["additionally"].apply(lambda x: "[]" if x is np.nan else x)

    dataframe["disciplines"] = dataframe["disciplines"].apply(ast.literal_eval)
    dataframe["additionally"] = dataframe["additionally"].apply(ast.literal_eval)

    dataframe["skills"] = dataframe.apply(lambda x: x["disciplines"] + x["additionally"], axis=1)
    dataframe["skills"] = dataframe["skills"].apply(lambda x: [item.lower() for item in x if isinstance(item, str)])
    dataframe["joined_skills"] = dataframe["skills"].apply(lambda x: " ".join(" ".join(x).split()))

    skillner_results = []
    for i in tqdm(range(len(dataframe))):
        annotations = skill_extractor.annotate(dataframe["joined_skills"][i])
        skillner_result = [dct["doc_node_value"] for dct in annotations["results"]["ngram_scored"]]
        skillner_results.append([item.split()[0] if len(item.split()) == 2 and (item.split()[0] == item.split()[1]) else item for item in skillner_result])

    dataframe.drop(["skills", "joined_skills"], axis=1, inplace=True)
    dataframe["skills"] = skillner_results

    dataframe = calculate_overlap_skills(dataframe)

    logging.info("Расчет признаков 21 и 22")
    dataframe['joined_all_languages'] = dataframe['all_languages'].apply(lambda x: ' '.join(x))

    vectorizer = TfidfVectorizer()
    vectorizer.fit(dataframe['joined_all_languages'])

    dataframe = calculate_overlap_languages_2(dataframe, vectorizer)

    logging.info("Расчет признаков 23 и 24")
    dataframe['joined_skills'] = dataframe['skills'].apply(lambda x: ' '.join(x))

    vectorizer = TfidfVectorizer()
    vectorizer.fit(dataframe['joined_skills'])

    dataframe = calculate_overlap_skills_2(dataframe, vectorizer)

    logging.info("Расчет признака 25")
    positive_leaders_markup_uniq = positive_leaders_markup.drop_duplicates(subset=["project_id"]).reset_index(drop=True)
    dataframe = dataframe.merge(positive_leaders_markup_uniq[["user_id", "project_id"]], on=["project_id"], how="left")
    dataframe = dataframe.rename({'user_id_x': 'user_id', 'user_id_y': 'leader_id'}, axis=1)
    dataframe['leader_id'] = dataframe['leader_id'].fillna(0)
    dataframe['leader_id'] = dataframe['leader_id'].apply(int)

    dataframe = dataframe[dataframe['date_created_wo_hours'] == TS_NODASH].reset_index(drop=True)
    dataframe['date_created_wo_hours'] = dataframe['date_created_wo_hours'].astype(str)

    dataframe_to_save = dataframe[[
        "user_id", "project_id", "vacancy_id", "date_created_wo_hours", "target"] + STUDENTS_FEATS
    ]

    dataloader.write_database(dataframe_to_save, STUDENTS_TABLE_NAME, scheme=SCHEME)


def main():
    students_appl, _, _, _, _ = read_tables()

    students = students_appl[['user_id']].drop_duplicates().reset_index(drop=True)

    students_appl['date_created_wo_hours'] = students_appl['date_created'].to_numpy().astype('datetime64[M]')

    active_vacancies = students_appl[students_appl['date_created_wo_hours'] == TS_NODASH].drop(['user_id', 'date_work_start'], axis=1).drop_duplicates(subset=['vacancy_id']).reset_index(drop=True)
    active_vacancies['date_work_start'] = None

    all_vacancies_id = active_vacancies.vacancy_id.tolist()
    logging.info(f"Всего студентов - {students.shape[0]} и вакансий - {len(all_vacancies_id)} на дату {TS_NODASH}")

    idx = 0
    while idx < len(all_vacancies_id):
        batch_active_vacancies = active_vacancies[active_vacancies["vacancy_id"].isin(all_vacancies_id[idx:idx + BATCH_PROCESSING_SIZE])].reset_index(drop=True)

        logging.info(batch_active_vacancies.shape)

        collect_features(students, students_appl, batch_active_vacancies)

        logging.info(f"Сохранены признаки студентов по {idx + BATCH_PROCESSING_SIZE} вакансиям")

        idx += BATCH_PROCESSING_SIZE

    logging.info("Признаки студентов по всем вакансиям сохранены!")


if __name__ == '__main__':
    main()
