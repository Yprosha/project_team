import sys
import logging
import os
from itertools import product

project_path = os.path.abspath(os.path.join(os.path.dirname('__file__'), '.'))
src_path = os.path.join(project_path, 'src')
sys.path.append(src_path)

import ast
import warnings
from pandas.errors import SettingWithCopyWarning
warnings.simplefilter(action='ignore', category=(SettingWithCopyWarning, FutureWarning))
import pandas as pd
import numpy as np
import spacy
from scipy.spatial import distance
from spacy.matcher import PhraseMatcher
from skillNer.general_params import SKILL_DB
from skillNer.skill_extractor_class import SkillExtractor
from tqdm import tqdm

from calculate_leaders_feats import *
from const import LEADERS_FEATS, TS_NODASH, BATCH_PROCESSING_SIZE, TABLE_NAME, SCHEME, LEADERS_TABLE_NAME
from utils import DataLoaderClickHouse
from settings import ClickHouseSettings
from footprint_dftools.clickhouse import ClickHouseConnection

logging.getLogger().setLevel(logging.INFO)

ch_settings = ClickHouseSettings()
CLickSettings = ClickHouseSettings()

connection_manager = ClickHouseConnection(
    host=CLickSettings.click_host, 
    username=CLickSettings.click_username, 
    password=CLickSettings.click_password
)
dataloader = DataLoaderClickHouse(
    CLickSettings.click_host, 
    CLickSettings.click_username, 
    CLickSettings.click_password
)

def read_tables():

    projects_path = os.path.join(project_path, 'data/other', f'projects.csv')
    projects = pd.read_csv(projects_path)

    projects_year_info_path = os.path.join(project_path, 'data/other', f'projects_year_info.csv')
    projects_year_info = pd.read_csv(projects_year_info_path)

    positive_leaders_markup_path = os.path.join(project_path, 'data/markup', f'positive_leaders_markup.csv')
    positive_leaders_markup = pd.read_csv(positive_leaders_markup_path)

    df_projects = connection_manager.read_database("SELECT * FROM cabinet.project_v2")
    df_users_to_project = connection_manager.read_database("SELECT * FROM cabinet.user_to_project")
    df_appls_to_project = connection_manager.read_database("SELECT * FROM cabinet.application_to_project")
    df_vacancy = connection_manager.read_database("SELECT * FROM cabinet.vacancy")

    return projects, projects_year_info, positive_leaders_markup, df_projects, df_users_to_project, df_appls_to_project, df_vacancy

def collect_features(df_leaders_markup, df_proj_year_info, df_projects, df_users_to_project, df_appls_to_project, df_vacancy):
    df_proj_year_info["date_created"] = df_proj_year_info["date_created"].astype("datetime64[ns]")
    df_proj_year_info["date_finish"] = df_proj_year_info["date_finish"].astype("datetime64[ns]")
    df_leaders_markup["date_work_start"] = df_leaders_markup["date_work_start"].astype("datetime64[ns]")
    project_text_features = ["target", "annotation", "competency", "result_exp", "resource"]

    df_leaders_makrup_w_proj_comp = df_leaders_markup.merge(
        df_proj_year_info[["project_id", *project_text_features, "date_created", "date_finish"]],
        on=["project_id"],
        how="left"
    )

    df_leaders_makrup_w_proj_comp.rename(columns={'target_x': 'target', 'target_y': 'project_target'}, inplace=True)
    # для фактических 1 подтянем проекты, которые перезапускались, а для 0 нет
    negatie_condition = (df_leaders_makrup_w_proj_comp["date_work_start"] >= df_leaders_makrup_w_proj_comp["date_created"])&\
        (df_leaders_makrup_w_proj_comp["date_work_start"] <= df_leaders_makrup_w_proj_comp["date_finish"])&\
        (df_leaders_makrup_w_proj_comp["target"]==0)

    positive_condition = (df_leaders_makrup_w_proj_comp["target"]==1)

    df_leaders_makrup_w_proj_comp = df_leaders_makrup_w_proj_comp[negatie_condition|positive_condition]
    date_corr_mask = (df_leaders_makrup_w_proj_comp["target"]==1)&\
    (df_leaders_makrup_w_proj_comp["date_work_start"]>df_leaders_makrup_w_proj_comp["date_finish"])

    df_leaders_makrup_w_proj_comp.loc[date_corr_mask, 'date_work_start'] = df_leaders_makrup_w_proj_comp.loc[date_corr_mask, 'date_created'].astype(str)
    df_leaders_makrup_w_proj_comp.loc[date_corr_mask, 'date_work_end'] = df_leaders_makrup_w_proj_comp.loc[date_corr_mask, 'date_finish'].astype(str)

    # Feature 1 
    # Сортируем DataFrame по user_id и date_created_wo_hours
    df_leaders_makrup_w_proj_comp_1 = df_leaders_makrup_w_proj_comp.sort_values(by=['user_id', 'date_created'])

    # Вычисляем кумулятивную сумму откликов для каждого user_id
    df_leaders_makrup_w_proj_comp_1['cnt_proj'] = df_leaders_makrup_w_proj_comp_1.groupby('user_id')['target'].cumsum()

    # Вычитаем значение target из cnt_appl, чтобы получить количество откликов до текущей даты
    df_leaders_makrup_w_proj_comp_1['cnt_proj'] = df_leaders_makrup_w_proj_comp_1['cnt_proj'] - df_leaders_makrup_w_proj_comp_1['target']

    # Берем минимум из счетчиков на текушую дату
    df_leaders_makrup_w_proj_comp_1['cnt_proj'] = df_leaders_makrup_w_proj_comp_1.groupby(['user_id', 'date_created'])['cnt_proj'].transform('min')

    assert len(df_leaders_makrup_w_proj_comp_1) == len(df_leaders_makrup_w_proj_comp_1)

    # Feature2
    df_leaders_makrup_w_proj_comp_2 = df_leaders_makrup_w_proj_comp_1.merge(
        df_projects[["id", "type"]],
        left_on=["project_id"],
        right_on=["id"],
        how="left"
    )
    df_leaders_makrup_w_proj_comp_2["type"] = df_leaders_makrup_w_proj_comp_2["type"].fillna("Неизвестно")

    df_leaders_makrup_w_proj_comp_2.rename(
        {
            "date_created": "date_proj_created",
            "date_finish": "date_proj_finish",
        },
        axis=1,
        inplace=True
    )
    # Сортируем DataFrame по user_id, type и date_created_wo_hours
    df_leaders_makrup_w_proj_comp_2 = df_leaders_makrup_w_proj_comp_2.sort_values(by=['user_id', 'type', 'date_proj_created'])

    # Вычисляем кумулятивную сумму откликов для каждой комбинации user_id и type
    df_leaders_makrup_w_proj_comp_2['cumsum'] = df_leaders_makrup_w_proj_comp_2.groupby(['user_id', 'type'])['target'].cumsum()

    # Создаем временный DataFrame, где сдвигаем cumsum вниз в пределах каждой группы
    df_leaders_makrup_w_proj_comp_2['cnt_proj_this_type_of_prj'] = df_leaders_makrup_w_proj_comp_2.groupby(['user_id', 'type'])['cumsum'].shift()

    # Заполняем NaN значения нулями (это будет для первой записи в каждой группе)
    df_leaders_makrup_w_proj_comp_2['cnt_proj_this_type_of_prj'].fillna(0, inplace=True)

    # Берем минимум из счетчиков на текушую дату
    df_leaders_makrup_w_proj_comp_2['cnt_proj_this_type_of_prj'] = df_leaders_makrup_w_proj_comp_2.groupby(['user_id', 'type', 'date_proj_created'])['cnt_proj_this_type_of_prj'].transform('min')

    # Удаляем временный столбец cumsum
    df_leaders_makrup_w_proj_comp_2.drop(columns=['cumsum'], inplace=True)

    df_leaders_makrup_w_proj_comp_2["cnt_proj_this_type_of_prj"] = df_leaders_makrup_w_proj_comp_2["cnt_proj_this_type_of_prj"].astype(int)

    assert len(df_leaders_makrup_w_proj_comp_2) == len(df_leaders_makrup_w_proj_comp_2)

    # Feature 3
    df_leaders_makrup_w_proj_comp_3 = df_leaders_makrup_w_proj_comp_2.copy()
    df_leaders_makrup_w_proj_comp_3['avg_participants_cnt'] = avg_parts_cnt(df_leaders_makrup_w_proj_comp_3, df_users_to_project)
    df_leaders_makrup_w_proj_comp_3['avg_participants_cnt'].fillna(0, inplace=True)

    # Feature 4
    df_appls_to_project["date_appl_created"] = df_appls_to_project["date_created"].astype("datetime64[ns]")
    df_appls_to_project_vc = df_appls_to_project.merge(
        df_vacancy[['id', 'project']],
        left_on=['vacancy_id'],
        right_on=['id'],
        how='left'
    )
    df_leaders_makrup_w_proj_comp_4 = df_leaders_makrup_w_proj_comp_3.copy()
    df_leaders_makrup_w_proj_comp_4['avg_applications_cnt'] = avg_appls_cnt(df_leaders_makrup_w_proj_comp_4, df_appls_to_project_vc)
    df_leaders_makrup_w_proj_comp_4['avg_applications_cnt'].fillna(0, inplace=True)

    # Feature 5
    df_leaders_makrup_w_proj_comp_4['avg_conversion'] = np.clip(
        df_leaders_makrup_w_proj_comp_4['avg_participants_cnt']/df_leaders_makrup_w_proj_comp_4['avg_applications_cnt'],
        0, 1
    )
    df_leaders_makrup_w_proj_comp_4.fillna(0, inplace=True)

    # Embedding 
    # feature 6 и feature 7 - евклидово расстояние между средним эмбеддингом компетенций прошлых проектов и текущим
    df = calculate_embeddings_feats(
        df_leaders_makrup_w_proj_comp_4, 
        project_path,
        "projects_competencies_emb.csv",
        "competencies_emb"
    )
    df.drop(columns=['date_created', 'date_finish'], inplace=True)

    # feature 8 и feature 9 - евклидово расстояние между средним эмбеддингом таргета прошлых проектов и текущим
    df = calculate_embeddings_feats(
        df, 
        project_path,
        "projects_target_emb.csv",
        "target_emb"
    )
    df.drop(columns=['date_created', 'date_finish'], inplace=True)

    # feature 10 и feature 11 - евклидово расстояние между средним эмбеддингом аннотаций прошлых проектов и текущим
    df = calculate_embeddings_feats(
        df,
        project_path,
        "projects_annotation_emb.csv",
        "annotation_emb"
    )
    df.drop(columns=['date_created', 'date_finish'], inplace=True)

    # feature 12 и feature 13 - евклидово расстояние между средним эмбеддингом ожидаемых результатов прошлых проектов и текущим
    df = calculate_embeddings_feats(
        df,
        project_path,
        "projects_result_exp_emb.csv",
        "result_exp_emb"
    )
    df.drop(columns=['date_created', 'date_finish'], inplace=True)
    # feature 14 и feature 15 - евклидово расстояние между средним эмбеддингом ресурсов прошлых проектов и текущим
    df = calculate_embeddings_feats(
        df,
        project_path,
        "projects_resource_emb.csv",
        "resource_emb"
    )
    df['date_work_start_m'] = df['date_work_start'].to_numpy().astype('datetime64[M]')
    df = df[df["date_work_start_m"]==TS_NODASH]
    df.drop(columns=['date_created', 'date_finish'], inplace=True)
    df['date_scoring'] = TS_NODASH
    # выбираем для сохранения необходимые поля 
    df_save = df[[
        "user_id", "project_id", "vacancy_id", "cnt_proj", "cnt_proj_this_type_of_prj", "avg_participants_cnt",
        "avg_applications_cnt", "avg_conversion", "euclidean_dist_projects_competencies",
        "euclidean_dist_this_type_projects_competencies", "euclidean_dist_projects_annotation",
        "euclidean_dist_this_type_projects_annotation", "euclidean_dist_projects_result_exp",
        "euclidean_dist_this_type_projects_result_exp", "euclidean_dist_projects_resource",
        "euclidean_dist_this_type_projects_resource", "euclidean_dist_projects_target",
        "euclidean_dist_this_type_projects_target", "target", "date_scoring"
    ]]
    # df_save = df_save[df_save['target']==0]
    dataloader.write_database(df_save, LEADERS_TABLE_NAME, scheme=SCHEME)



def main():
    projects, projects_year_info, positive_leaders_markup, df_projects, df_users_to_project, df_appls_to_project, df_vacancy = read_tables()
    project_candidates = positive_leaders_markup.copy()
    project_candidates['date_work_start_m'] = project_candidates['date_work_start'].to_numpy().astype('datetime64[M]')
    project_candidates = project_candidates[project_candidates["date_work_start_m"]==TS_NODASH]
    project_candidates = project_candidates.groupby(by=['project_id'], as_index=False).first().reset_index(drop=True)
    all_project_ids = project_candidates['project_id'].unique()
    
    positive_leaders_markup['target'] = 1
    # positive_leaders_markup['date_work_start_m'] = positive_leaders_markup['date_work_start'].to_numpy().astype('datetime64[M]')
    all_leader_ids = positive_leaders_markup.user_id.unique()
    logging.info(f"Всего руквоводителей - {all_leader_ids.shape[0]} и проектов - {len(project_candidates)} на дату {TS_NODASH}")


    idx = 0
    while idx < len(all_leader_ids):
        leader_ids = all_leader_ids[idx:idx + BATCH_PROCESSING_SIZE]
        # Используем product из itertools, чтобы сгенерировать все возможные пары
        all_possible_pairs = pd.DataFrame(product(leader_ids, all_project_ids), columns=['user_id', 'project_id'])
        # Объединяем полный список пар с исходным DataFrame
        # В результате получаем аналог FULL OUTER JOIN в SQL,
        # но без строк, где user_id и project_id равны (по условию неравенства)
        merged_df = all_possible_pairs.merge(project_candidates, on=['user_id', 'project_id'], how='outer', indicator=True)
        # Фильтруем результат, исключая существующие пары
        non_existing_pairs = merged_df[merged_df['_merge'] == 'left_only'].drop(columns='_merge')[['user_id', 'project_id']]
        batch_project_candidates = non_existing_pairs.merge(project_candidates, how='left', on='project_id')
        batch_project_candidates = batch_project_candidates.drop(columns='user_id_y')
        batch_project_candidates = batch_project_candidates.rename(columns={'user_id_x': 'user_id'})
        batch_project_candidates['target'] = 0

        res_df = pd.concat([positive_leaders_markup, batch_project_candidates])
        res_df = res_df[res_df['user_id'].isin(leader_ids)]
        collect_features(res_df, projects_year_info,
            df_projects, df_users_to_project, df_appls_to_project, df_vacancy
        )

        logging.info(f"Сохранены признаки по {idx + BATCH_PROCESSING_SIZE} руководитлеям")
        # logging.info(f"Реальных пар: {batch_project_candidates['target'].sum()} | Синтетических: {(batch_project_candidates['target']==0).sum()}")

        idx += BATCH_PROCESSING_SIZE

    logging.info("Признаки руководителей по всем проектам сохранены!")


if __name__ == '__main__':
    main()