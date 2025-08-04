import sys
import os
import pandas as pd
import numpy as np
import spacy
from scipy.spatial import distance
from spacy.matcher import PhraseMatcher
from skillNer.general_params import SKILL_DB
from skillNer.skill_extractor_class import SkillExtractor
from tqdm import tqdm
import ast


def calc_eucl_dist(competencies_emb, mean_projects_embedding):
    if len(mean_projects_embedding) == 0:
        return None
    
    assert len(mean_projects_embedding)== len(competencies_emb)
    return distance.euclidean(np.array(mean_projects_embedding), np.array(competencies_emb))

def calculate_embeddings_feats(df, project_path, embeddings_file, column_name):
    data_path = os.path.join(project_path, 'data/embeddings', embeddings_file)
    df_projects_w_emb = pd.read_csv(data_path)
    
    # 1 STEP: вычисление фичи для проекта
    df_projects_w_emb["date_created"] = df_projects_w_emb["date_created"].astype("datetime64[ns]")
    df_projects_w_emb["date_finish"] = df_projects_w_emb["date_finish"].astype("datetime64[ns]")
    
    df_w_emb = df.merge(
        df_projects_w_emb[["project_id", "date_created", "date_finish", column_name]],
        left_on=["project_id", "date_proj_created", "date_proj_finish"],
        right_on=["project_id", "date_created", "date_finish"],
        how="inner" 
    )
    assert len(df_w_emb) == len(df)
    
    df_w_emb = df_w_emb.sort_values(by=["user_id", "date_created"])
    df_w_emb[column_name] = df_w_emb[column_name].apply(ast.literal_eval)
    df_w_emb.reset_index(drop=True, inplace=True)

    mean_embeddings = []

    for idx, row in tqdm(df_w_emb.iterrows()):
        historical_data = df_w_emb[(df_w_emb["user_id"] == row["user_id"]) & (df_w_emb["target"] == 1) & (df_w_emb.index < idx)]
        if not historical_data.empty:
            mean_embedding = historical_data[column_name].apply(pd.Series).mean().tolist()
        else:
            mean_embedding = []

        mean_embeddings.append(mean_embedding)

    df_w_emb[f"mean_projects_{column_name}"] = mean_embeddings
    
    df_w_emb[f"euclidean_dist_projects_{column_name[:-4]}"] = df_w_emb.apply(
        lambda x: calc_eucl_dist(x[column_name], x[f"mean_projects_{column_name}"]), axis=1
    )
    
    
    # 2 STEP: вычисление фичи для данного типа проекта
    df_w_emb = df_w_emb.sort_values(by=["user_id", "type", "date_created"])
    df_w_emb.reset_index(drop=True, inplace=True)

    mean_embeddings = []

    for idx, row in tqdm(df_w_emb.iterrows()):
        historical_data = df_w_emb[(df_w_emb["user_id"] == row["user_id"]) & (df_w_emb["type"] == row["type"]) & (df_w_emb["target"] == 1) & (df_w_emb.index < idx)]
        if not historical_data.empty:
            mean_embedding = historical_data[column_name].apply(pd.Series).mean().tolist()
        else:
            mean_embedding = []

        mean_embeddings.append(mean_embedding)

    df_w_emb[f"mean_this_type_projects_{column_name}"] = mean_embeddings
    
    df_w_emb[f"euclidean_dist_this_type_projects_{column_name[:-4]}"] = df_w_emb.apply(
        lambda x: calc_eucl_dist(x[column_name], x[f"mean_this_type_projects_{column_name}"]), axis=1
    )
    
    return df_w_emb


def avg_parts_cnt(df: pd.DataFrame, df_users_to_project: pd.DataFrame) -> list[int]:
    feature = []
    
    for id_, row in tqdm(df.iterrows()):
        projects = set(df[(df['user_id']==row.user_id)&(df['date_work_start']<row.date_work_start)&(df['target']==1)]['project_id'])

        df_valid_users = df_users_to_project[
            (df_users_to_project['project'].isin(projects))&\
            (df_users_to_project['date_work_start']<row.date_work_start)
        ]
        participates_cnt = df_valid_users.groupby(by=['project'], as_index=False).user.count()
        feature.append(participates_cnt.user.mean())
    
    return feature


def avg_appls_cnt(df: pd.DataFrame, df_appls_to_project_vc: pd.DataFrame) -> list[int]:
    feature = []
    
    for id_, row in tqdm(df.iterrows()):
        projects = set(df[(df['user_id']==row.user_id)&(df['date_work_start']<row.date_work_start)&(df['target']==1)]['project_id'])

        df_valid_appls = df_appls_to_project_vc[
            (df_appls_to_project_vc['project'].isin(projects))&\
            (df_appls_to_project_vc['date_appl_created']<row.date_work_start)
        ]
        applications_cnt = df_valid_appls.groupby(by=['project'], as_index=False).user_id.count()
        feature.append(applications_cnt.user_id.mean())
    
    return feature