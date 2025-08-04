import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity


def parse_list(x):
    """
    Превращает список из строки в python list
    """
    try:
        return json.loads(x.replace("'", '"'))
    except:
        return []


def calc_eucl_dist(competencies_emb, mean_projects_embedding):
    """
    Считает евклидово расстояние между двумя эмбеддингами
    """
    if len(mean_projects_embedding) == 0:
        return None

    assert len(mean_projects_embedding) == len(competencies_emb)
    return np.linalg.norm(np.array(mean_projects_embedding) - np.array(competencies_emb))


def combine_skills(series):
    """
    Собирает уникальные навыки
    """
    all_skills_set = set()
    for skills in series:
        try:
            all_skills_set.update(skills.keys())
        except:
            all_skills_set.update(skills)
    return list(all_skills_set)


def calculate_vac_embeddings_feats(df, project_path, embeddings_file, column_name):
    """
    Считает признаки по эмбеддингам  вакансий
    """
    data_path = os.path.join(project_path, 'data/embeddings', embeddings_file)
    df_projects_w_emb = pd.read_csv(data_path, converters={column_name: parse_list})

    # 1 STEP: вычисление фичи для проекта
    df_w_emb = df.merge(
        df_projects_w_emb[["project", "id", column_name]],
        left_on=["project_id", "vacancy_id"],
        right_on=["project", "id"],
        how="inner"
    )

    df_w_emb = df_w_emb.sort_values(by=["user_id", "date_created_wo_hours"])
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
    df_w_emb = df_w_emb.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_emb.reset_index(drop=True, inplace=True)

    df_w_emb.drop([f"mean_projects_{column_name}"], axis=1, inplace=True)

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

    df_w_emb.drop([column_name, f"mean_this_type_projects_{column_name}"], axis=1, inplace=True)

    return df_w_emb


def calculate_embeddings_feats(df, project_path, embeddings_file, column_name):
    """
    Считаем признаки по эмбеддингам проекта
    """
    data_path = os.path.join(project_path, 'data/embeddings', embeddings_file)
    df_projects_w_emb = pd.read_csv(data_path, converters={column_name: parse_list})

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

    df_w_emb = df_w_emb.sort_values(by=["user_id", "date_created_wo_hours"])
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
    df_w_emb = df_w_emb.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_emb.reset_index(drop=True, inplace=True)

    df_w_emb.drop([f"mean_projects_{column_name}"], axis=1, inplace=True)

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

    df_w_emb.drop(["date_created", "date_finish", column_name, f"mean_this_type_projects_{column_name}"], axis=1, inplace=True)

    return df_w_emb


def calculate_overlap_languages(df_w_lang):
    """
    Считает пересечение технологий из Gitlab
    """
    df_w_lang = df_w_lang.sort_values(by=["user_id", "date_created_wo_hours"])
    df_w_lang.reset_index(drop=True, inplace=True)

    hist_projects_lang = []

    for idx, row in tqdm(df_w_lang.iterrows()):
        historical_data = df_w_lang[(df_w_lang["user_id"] == row["user_id"]) & (df_w_lang["target"] == 1) & (df_w_lang.index < idx)]
        if not historical_data.empty:
            hist_student_projects_lang = historical_data.groupby("user_id")["all_languages"].apply(combine_skills).tolist()[0]
        else:
            hist_student_projects_lang = []

        hist_projects_lang.append(hist_student_projects_lang)

    df_w_lang["hist_projects_lang"] = hist_projects_lang
    df_w_lang["cnt_overlap_projects_lang"] = df_w_lang.apply(
        lambda x: len(set(x["hist_projects_lang"]) & set(x["all_languages"])), axis=1
    )

    df_w_lang = df_w_lang.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_lang.reset_index(drop=True, inplace=True)

    hist_this_type_projects_lang = []

    for idx, row in tqdm(df_w_lang.iterrows()):
        historical_data = df_w_lang[(df_w_lang["user_id"] == row["user_id"]) & (df_w_lang["type"] == row["type"]) & (df_w_lang["target"] == 1) & (df_w_lang.index < idx)]
        if not historical_data.empty:
            hist_student_this_type_projects_lang = historical_data.groupby("user_id")["all_languages"].apply(combine_skills).tolist()[0]
        else:
            hist_student_this_type_projects_lang = []

        hist_this_type_projects_lang.append(hist_student_this_type_projects_lang)

    df_w_lang["hist_this_type_projects_lang"] = hist_this_type_projects_lang
    df_w_lang["cnt_overlap_this_type_projects_lang"] = df_w_lang.apply(
        lambda x: len(set(x["hist_this_type_projects_lang"]) & set(x["all_languages"])), axis=1
    )

    return df_w_lang


def calculate_overlap_skills(df_w_skills):
    """
    Считает пересечение технологий из описания вакансии
    """
    df_w_skills = df_w_skills.sort_values(by=["user_id", "date_created_wo_hours"])
    df_w_skills.reset_index(drop=True, inplace=True)

    hist_projects_skills = []

    for idx, row in tqdm(df_w_skills.iterrows()):
        historical_data = df_w_skills[(df_w_skills["user_id"] == row["user_id"]) & (df_w_skills["target"] == 1) & (df_w_skills.index < idx)]
        if not historical_data.empty:
            hist_student_projects_skills = historical_data.groupby("user_id")["skills"].apply(combine_skills).tolist()[0]
        else:
            hist_student_projects_skills = []

        hist_projects_skills.append(hist_student_projects_skills)

    df_w_skills["hist_projects_skills"] = hist_projects_skills
    df_w_skills["cnt_overlap_projects_skills"] = df_w_skills.apply(
        lambda x: len(set(x["hist_projects_skills"]) & set(x["skills"])), axis=1
    )

    df_w_skills = df_w_skills.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_skills.reset_index(drop=True, inplace=True)

    hist_this_type_projects_skills = []

    for idx, row in tqdm(df_w_skills.iterrows()):
        historical_data = df_w_skills[(df_w_skills["user_id"] == row["user_id"]) & (df_w_skills["type"] == row["type"]) & (df_w_skills["target"] == 1) & (df_w_skills.index < idx)]
        if not historical_data.empty:
            hist_student_this_type_projects_skills = historical_data.groupby("user_id")["skills"].apply(combine_skills).tolist()[0]
        else:
            hist_student_this_type_projects_skills = []

        hist_this_type_projects_skills.append(hist_student_this_type_projects_skills)

    df_w_skills["hist_this_type_projects_skills"] = hist_this_type_projects_skills
    df_w_skills["cnt_overlap_this_type_projects_skills"] = df_w_skills.apply(
        lambda x: len(set(x["hist_this_type_projects_skills"]) & set(x["skills"])), axis=1
    )

    return df_w_skills


def calculate_overlap_languages_2(df_w_lang, vectorizer):
    """
    Считает косинусную близость между векторами по технологиям из Gitlab
    """
    df_w_lang = df_w_lang.sort_values(by=["user_id", "date_created_wo_hours"])
    df_w_lang.reset_index(drop=True, inplace=True)

    hist_projects_lang = []

    for idx, row in tqdm(df_w_lang.iterrows()):
        historical_data = df_w_lang[(df_w_lang["user_id"] == row["user_id"]) & (df_w_lang["target"] == 1) & (df_w_lang.index < idx)]
        if not historical_data.empty:
            hist_student_projects_lang = historical_data.groupby("user_id")["all_languages"].apply(combine_skills).tolist()[0]
        else:
            hist_student_projects_lang = []

        hist_projects_lang.append(hist_student_projects_lang)

    df_w_lang["hist_projects_lang"] = hist_projects_lang
    df_w_lang["joined_hist_projects_lang"] = df_w_lang["hist_projects_lang"].apply(lambda x: " ".join(x))
    df_w_lang["joined_all_languages"] = df_w_lang["all_languages"].apply(lambda x: " ".join(x))

    df_w_lang["tfidf_hist_projects_lang"] = np.squeeze(np.asarray(vectorizer.transform(df_w_lang["joined_hist_projects_lang"]).todense())).tolist()
    df_w_lang["tfidf_all_languages"] = np.squeeze(np.asarray(vectorizer.transform(df_w_lang["joined_all_languages"]).todense())).tolist()

    df_w_lang["cosine_sim_lang"] = df_w_lang.apply(
        lambda x: cosine_similarity([x["tfidf_hist_projects_lang"], x["tfidf_all_languages"]])[0][1], axis=1
    )

    df_w_lang = df_w_lang.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_lang.reset_index(drop=True, inplace=True)

    df_w_lang.drop(["tfidf_hist_projects_lang"], axis=1, inplace=True)

    hist_this_type_projects_lang = []

    for idx, row in tqdm(df_w_lang.iterrows()):
        historical_data = df_w_lang[(df_w_lang["user_id"] == row["user_id"]) & (df_w_lang["type"] == row["type"]) & (df_w_lang["target"] == 1) & (df_w_lang.index < idx)]
        if not historical_data.empty:
            hist_student_this_type_projects_lang = historical_data.groupby("user_id")["all_languages"].apply(combine_skills).tolist()[0]
        else:
            hist_student_this_type_projects_lang = []

        hist_this_type_projects_lang.append(hist_student_this_type_projects_lang)

    df_w_lang["hist_this_type_projects_lang"] = hist_this_type_projects_lang
    df_w_lang["joined_hist_this_type_projects_lang"] = df_w_lang["hist_this_type_projects_lang"].apply(lambda x: " ".join(x))
    df_w_lang["joined_all_languages"] = df_w_lang["all_languages"].apply(lambda x: " ".join(x))

    df_w_lang["tfidf_hist_this_type_projects_lang"] = np.squeeze(np.asarray(vectorizer.transform(df_w_lang["joined_hist_this_type_projects_lang"]).todense())).tolist()
    df_w_lang["tfidf_all_languages"] = np.squeeze(np.asarray(vectorizer.transform(df_w_lang["joined_all_languages"]).todense())).tolist()

    df_w_lang["cosine_sim_this_type_projects_lang"] = df_w_lang.apply(
        lambda x: cosine_similarity([x["tfidf_hist_this_type_projects_lang"], x["tfidf_all_languages"]])[0][1], axis=1
    )

    df_w_lang.drop(["tfidf_hist_this_type_projects_lang", "tfidf_all_languages"], axis=1, inplace=True)

    return df_w_lang


def calculate_overlap_skills_2(df_w_skills, vectorizer):
    """
    Считает косинусную близость между векторами по технологиям из описания вакансий
    """
    df_w_skills = df_w_skills.sort_values(by=["user_id", "date_created_wo_hours"])
    df_w_skills.reset_index(drop=True, inplace=True)

    hist_projects_skills = []

    for idx, row in tqdm(df_w_skills.iterrows()):
        historical_data = df_w_skills[(df_w_skills["user_id"] == row["user_id"]) & (df_w_skills["target"] == 1) & (df_w_skills.index < idx)]
        if not historical_data.empty:
            hist_student_projects_skills = historical_data.groupby("user_id")["skills"].apply(combine_skills).tolist()[0]
        else:
            hist_student_projects_skills = []

        hist_projects_skills.append(hist_student_projects_skills)

    df_w_skills["hist_projects_skills"] = hist_projects_skills
    df_w_skills["joined_hist_projects_skills"] = df_w_skills["hist_projects_skills"].apply(lambda x: " ".join(x))
    df_w_skills["joined_skills"] = df_w_skills["skills"].apply(lambda x: " ".join(x))

    df_w_skills["tfidf_hist_projects_skills"] = np.squeeze(np.asarray(vectorizer.transform(df_w_skills["joined_hist_projects_skills"]).todense())).tolist()
    df_w_skills["tfidf_skills"] = np.squeeze(np.asarray(vectorizer.transform(df_w_skills["joined_skills"]).todense())).tolist()

    df_w_skills["cosine_sim_skills"] = df_w_skills.apply(
        lambda x: cosine_similarity([x["tfidf_hist_projects_skills"], x["tfidf_skills"]])[0][1], axis=1
    )

    df_w_skills = df_w_skills.sort_values(by=["user_id", "type", "date_created_wo_hours"])
    df_w_skills.reset_index(drop=True, inplace=True)

    df_w_skills.drop(["tfidf_hist_projects_skills"], axis=1, inplace=True)

    hist_this_type_projects_skills = []

    for idx, row in tqdm(df_w_skills.iterrows()):
        historical_data = df_w_skills[(df_w_skills["user_id"] == row["user_id"]) & (df_w_skills["type"] == row["type"]) & (df_w_skills["target"] == 1) & (df_w_skills.index < idx)]
        if not historical_data.empty:
            hist_student_this_type_projects_skills = historical_data.groupby("user_id")["skills"].apply(combine_skills).tolist()[0]
        else:
            hist_student_this_type_projects_skills = []

        hist_this_type_projects_skills.append(hist_student_this_type_projects_skills)

    df_w_skills["hist_this_type_projects_skills"] = hist_this_type_projects_skills
    df_w_skills["joined_hist_thist_type_projects_skills"] = df_w_skills["hist_this_type_projects_skills"].apply(lambda x: " ".join(x))
    df_w_skills["joined_skills"] = df_w_skills["skills"].apply(lambda x: " ".join(x))

    df_w_skills["tfidf_hist_this_type_projects_skills"] = np.squeeze(np.asarray(vectorizer.transform(df_w_skills["joined_hist_thist_type_projects_skills"]).todense())).tolist()
    df_w_skills["tfidf_skills"] = np.squeeze(np.asarray(vectorizer.transform(df_w_skills["joined_skills"]).todense())).tolist()

    df_w_skills["cosine_sim_this_type_projects_skills"] = df_w_skills.apply(
        lambda x: cosine_similarity([x["tfidf_hist_this_type_projects_skills"], x["tfidf_skills"]])[0][1], axis=1
    )

    df_w_skills.drop(["tfidf_hist_this_type_projects_skills", "tfidf_skills"], axis=1, inplace=True)

    return df_w_skills
