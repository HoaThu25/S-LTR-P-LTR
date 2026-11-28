"""
Main functions for load data
Adapted from Yufeng Zhang (2024) for MIMIC-IV Heart Failure Dataset (mimic_hf_clean.csv)
"""

import os
import csv
import copy
from collections import Counter
import numpy as np
from numpy import genfromtxt
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)

def _resolve_csv_path():
    for candidate in [
        os.path.join(_THIS_DIR, 'mimic_hf_clean.csv'),
        os.path.join(_PARENT_DIR, 'mimic_hf_clean.csv'),
        './mimic_hf_clean.csv',
        '../mimic_hf_clean.csv'
    ]:
        if os.path.exists(candidate):
            return candidate
    return os.path.join(_PARENT_DIR, 'mimic_hf_clean.csv')

def _resolve_embeddings_root(default_root='../data_temp'):
    for candidate in [
        default_root,
        os.path.join(_PARENT_DIR, 'data_temp'),
        os.path.join(_THIS_DIR, 'data_temp'),
        './data_temp'
    ]:
        if os.path.exists(os.path.join(candidate, 'sgns_embedding.csv')):
            return candidate
    return os.path.join(_PARENT_DIR, 'data_temp')

HT_code = set([
    '33940', '00580', '33944', '33945', '33975', '33976', '33977', '33978', '33981',
    '02YA0Z0', '33979', '33980', '33982', '33983', '93750', '02HA0QZ',
    'I97.0', 'I97.110', 'I97.120', 'I97.130', 'I97.190', 'T82.897', 'T86.298',
    'Z76.82', 'Z95.811', '02YA0Z1', '02WA0QZ', '02PA0QZ', '33289', '93264', '33993',
    'I970', 'I97110', 'I97120', 'I97130', 'I97190', 'T82897', 'T86298', 'Z7682', 'Z95811'
])


def generate_sgns_embeddings(sentence_ls, embeddings_root, dim=100, k_neg=5, random_state=1995):
    os.makedirs(embeddings_root, exist_ok=True)
    emb_file = os.path.join(embeddings_root, 'sgns_embedding.csv')
    names_file = os.path.join(embeddings_root, 'sgns_row_names.csv')

    code_counts = Counter(c for s in sentence_ls for c in s)
    vocab = [c for c, _ in code_counts.most_common()]
    word_index = {c: i for i, c in enumerate(vocab)}
    M = len(vocab)

    rows, cols = [], []
    for i, s in enumerate(sentence_ls):
        uniq_idx = list(dict.fromkeys(word_index[c] for c in s if c in word_index))
        rows.extend([i] * len(uniq_idx))
        cols.extend(uniq_idx)

    B_mat = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(sentence_ls), M))
    C = (B_mat.T @ B_mat).tocoo()

    total_pairs = float(C.data.sum())
    word_freq = np.array(C.sum(axis=1)).flatten()
    denom = word_freq[C.row] * word_freq[C.col] + 1e-8
    pmi_val = np.log((C.data * total_pairs) / denom + 1e-8) - np.log(float(k_neg))
    sppmi_data = np.maximum(pmi_val, 0.0)
    SPPMI = csr_matrix((sppmi_data, (C.row, C.col)), shape=(M, M))

    svd = TruncatedSVD(n_components=dim, random_state=random_state)
    U = svd.fit_transform(SPPMI)
    sigma_sqrt = np.sqrt(svd.singular_values_ + 1e-8)
    embedding = (U / sigma_sqrt).astype(np.float32)
    embedding = embedding / (np.std(embedding) + 1e-8)

    np.savetxt(emb_file, embedding, delimiter=',', fmt='%.6f')
    with open(names_file, 'w', newline='') as f:
        writer = csv.writer(f, delimiter=',')
        writer.writerow(vocab)

    print("The shape of embeddings:", embedding.shape)
    return embedding, embedding, word_index


def read_embeddings_and_names(embeddings_root='../data_temp', sentence_ls=None, dim=100):
    embeddings_root = _resolve_embeddings_root(embeddings_root)
    emb_file = os.path.join(embeddings_root, 'sgns_embedding.csv')
    names_file = os.path.join(embeddings_root, 'sgns_row_names.csv')

    if not (os.path.exists(emb_file) and os.path.exists(names_file)):
        if sentence_ls is None:
            raise FileNotFoundError("SGNS embedding files not found.")
        return generate_sgns_embeddings(sentence_ls, embeddings_root, dim=dim)

    embedding = genfromtxt(emb_file, delimiter=',').astype(np.float32)
    print("The shape of embeddings:", embedding.shape)

    embedding_names = []
    with open(names_file, "r") as f:
        reader = csv.reader(f, delimiter=",")
        for line in reader:
            embedding_names.extend(line)
    embedding_names = np.array(embedding_names)
    word_index = dict(zip(embedding_names, range(len(embedding_names))))
    select_embeddings = embedding.copy()

    return embedding, select_embeddings, word_index


def Global_Average_embeddings(word_index, select_embeddings, sentence_ls):
    pooling_embeddings = []
    for single_sentence in sentence_ls:
        code_name_index = [word_index[k] for k in single_sentence if k in word_index]
        if len(code_name_index) > 0:
            single_embeddings = np.nanmean(np.take(select_embeddings, code_name_index, axis=0), axis=0)
        else:
            single_embeddings = np.zeros(select_embeddings.shape[1], dtype=np.float32)
        pooling_embeddings.append(single_embeddings)
    pooling_embeddings = np.stack(pooling_embeddings, axis=0).astype(np.float32)
    return pooling_embeddings


def Index_Tensor_embeddings(word_index, sentence_ls):
    uniq_lists = []
    max_len = 1
    for single_sentence in sentence_ls:
        idx_ls = list(dict.fromkeys(word_index[w] for w in single_sentence if w in word_index))
        uniq_lists.append(idx_ls)
        if len(idx_ls) > max_len:
            max_len = len(idx_ls)

    idx_mat = np.full((len(sentence_ls), max_len), -1, dtype=np.int32)
    for i, idx_ls in enumerate(uniq_lists):
        if len(idx_ls) > 0:
            idx_mat[i, :len(idx_ls)] = idx_ls
    return idx_mat


def load_data_main(pooling_methods='attention', save_file=False, time_unit='days', csv_path=None, embeddings_root='../data_temp'):
    if csv_path is None:
        csv_path = _resolve_csv_path()
    df = pd.read_csv(csv_path)

    code_col = 'icd_codes' if 'icd_codes' in df.columns else 'icd_code_str'
    raw_sentences = [str(s).split() for s in df[code_col].fillna('')]

    first_sentence_ls = []
    for ls in raw_sentences:
        new_ls = [d for d in ls if not (d.startswith('Z95') or d.startswith('Z94') or d.startswith('Z98') or d in HT_code)]
        if len(new_ls) == 0:
            new_ls = ls
        first_sentence_ls.append(new_ls)

    print('The average length of medical sentences of label 1 and 2: {}'.format(int(np.mean([len(i) for i in first_sentence_ls]))))
    print('The number of records with label 1 and 2 are : ', df.shape[0])
    print('The number of sentences:', len(first_sentence_ls))

    if 'time_elapse_days' in df.columns:
        time_elapse = df['time_elapse_days'].values.astype(np.float32)
    else:
        t1 = pd.to_datetime(df['admittime'])
        t2 = pd.to_datetime(df['next_admittime'])
        time_elapse = (t2 - t1).dt.days.values.astype(np.float32)

    if time_unit == 'months':
        time_elapse = np.round(time_elapse / 30.0, 1)

    full_embeddings, select_embeddings, word_index = read_embeddings_and_names(
        embeddings_root=embeddings_root, sentence_ls=first_sentence_ls, dim=100
    )

    if pooling_methods == 'global_average':
        first_embeddings = Global_Average_embeddings(word_index, select_embeddings, first_sentence_ls)
    elif pooling_methods == 'attention':
        first_embeddings = Index_Tensor_embeddings(word_index, first_sentence_ls)
    else:
        raise ValueError(f"Unsupported pooling_methods: {pooling_methods}")

    select_scaler_names = ['first48h_BP_mean', 'first48h_HeartRate_mean', 'first48h_CHLOR', 'first48h_SOD']
    lab_df = df[select_scaler_names].copy()
    if 'anchor_age' in df.columns and lab_df['first48h_CHLOR'].std() == 0:
        lab_df['first48h_CHLOR'] = df['anchor_age'].astype(np.float32)
    if 'gender' in df.columns and lab_df['first48h_SOD'].std() == 0:
        lab_df['first48h_SOD'] = (df['gender'] == 'M').astype(np.float32)
    lab_scalers = lab_df.values.astype(np.float32)

    imp = SimpleImputer(missing_values=np.nan, strategy='median')
    lab_features = imp.fit_transform(lab_scalers).astype(np.float32)

    main_features = first_embeddings
    patient_ID = df['subject_id'].values.astype(np.int64)
    labels = df['label'].values.astype(np.int64)

    print('Pos sample : {}  and Neg samples: {}'.format(np.sum(labels == 1), np.sum(labels == 0)))
    print('***********************************************************************')
    print('Statistics for time elapse: the min is {} and the max is {} days.'.format(np.min(time_elapse), np.max(time_elapse)))
    print('main_features shape:', main_features.shape)
    print('lab_features shape:', lab_features.shape)
    print('time_elapse shape:', time_elapse.shape)
    print('pos shape:', np.sum(labels == 1))
    print('neg shape:', np.sum(labels == 0))
    print('labels shape:', labels.shape)
    print('patient_ID shape:', patient_ID.shape)
    print('total patient:', len(np.unique(patient_ID)))
    print('***********************************************************************')

    dataset = {
        'main_features': main_features,
        'embeddings': full_embeddings,
        'word_index': word_index,
        'code_num': full_embeddings.shape[0],
        'lab_features': lab_features,
        'time_elapse': time_elapse,
        'labels': labels,
        'patient_ID': patient_ID
    }
    if save_file:
        emb_dir = _resolve_embeddings_root(embeddings_root)
        os.makedirs(emb_dir, exist_ok=True)
        np.save(os.path.join(emb_dir, 'MLP_EHR_dict_{}.npy'.format(pooling_methods)), dataset)

    return dataset


if __name__ == '__main__':
    dataset = load_data_main(pooling_methods='global_average', save_file=False)
