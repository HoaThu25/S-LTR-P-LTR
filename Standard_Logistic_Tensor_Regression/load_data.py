
"""
Load data for MIMIC-IV Heart Failure
Adapted from Yufeng Zhang (2024).

Changes:
1. Robust ICD code parsing.
2. Remove invalid CHLOR/SOD substitutions.
3. Keep raw lab features; imputation is fitted on training data only.
4. Handle embedding dimensions when vocabulary is small.
5. Sort admissions chronologically.
"""

import os
import csv
import ast
import re
from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)


def _resolve_csv_path():
    candidates = [
        os.path.join(_THIS_DIR, "mimic_hf_clean.csv"),
        os.path.join(_PARENT_DIR, "mimic_hf_clean.csv"),
        "./mimic_hf_clean.csv",
        "../mimic_hf_clean.csv"
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        "Cannot find mimic_hf_clean.csv. "
        "Please put it in the project folder."
    )


def _resolve_embeddings_root(default_root="../data_temp"):
    candidates = [
        default_root,
        os.path.join(_PARENT_DIR, "data_temp"),
        os.path.join(_THIS_DIR, "data_temp"),
        "./data_temp"
    ]

    for candidate in candidates:
        if os.path.exists(
            os.path.join(candidate, "sgns_embedding.csv")
        ):
            return candidate

    return os.path.join(_PARENT_DIR, "data_temp")


HT_code = set([
    "33940", "00580", "33944", "33945", "33975", "33976",
    "33977", "33978", "33981", "02YA0Z0", "33979", "33980",
    "33982", "33983", "93750", "02HA0QZ", "I97.0", "I97.110",
    "I97.120", "I97.130", "I97.190", "T82.897", "T86.298",
    "Z76.82", "Z95.811", "02YA0Z1", "02WA0QZ", "02PA0QZ",
    "33289", "93264", "33993", "I970", "I97110", "I97120",
    "I97130", "I97190", "T82897", "T86298", "Z7682",
    "Z95811"
])


# ---------------------------------------------------------
# 1. PARSE ICD CODES
# ---------------------------------------------------------

def parse_icd_codes(value):
    """
    Support:
    - ['I50.9', 'I25.1']
    - I50.9,I25.1
    - I50.9 I25.1
    - Single ICD code
    """

    if pd.isna(value):
        return []

    if isinstance(value, (list, tuple, set)):
        return [
            str(x).strip().upper()
            for x in value
            if str(x).strip()
        ]

    text = str(value).strip()

    if not text:
        return []

    # Try parsing Python-list-like strings
    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, (list, tuple, set)):
            return [
                str(x).strip().upper()
                for x in parsed
                if str(x).strip()
            ]
    except (ValueError, SyntaxError):
        pass

    # Extract ICD-like codes
    codes = re.findall(
        r"(?<![A-Za-z0-9])[A-Za-z]?[0-9][A-Za-z0-9]*"
        r"(?:\.[A-Za-z0-9]+)?(?![A-Za-z0-9])",
        text
    )

    return [code.upper() for code in codes]


# ---------------------------------------------------------
# 2. GENERATE SGNS EMBEDDINGS
# ---------------------------------------------------------

def generate_sgns_embeddings(
    sentence_ls,
    embeddings_root,
    dim=100,
    k_neg=5,
    random_state=1995
):

    os.makedirs(embeddings_root, exist_ok=True)

    emb_file = os.path.join(
        embeddings_root, "sgns_embedding.csv"
    )

    names_file = os.path.join(
        embeddings_root, "sgns_row_names.csv"
    )

    code_counts = Counter(
        code for sentence in sentence_ls for code in sentence
    )

    vocab = [code for code, _ in code_counts.most_common()]
    word_index = {code: i for i, code in enumerate(vocab)}

    M = len(vocab)

    if M == 0:
        raise ValueError("No ICD codes found in the dataset.")

    # Build patient-admission x ICD matrix
    rows, cols = [], []

    for i, sentence in enumerate(sentence_ls):
        unique_idx = list(dict.fromkeys(
            word_index[code]
            for code in sentence
            if code in word_index
        ))

        rows.extend([i] * len(unique_idx))
        cols.extend(unique_idx)

    B_mat = csr_matrix(
        (
            np.ones(len(rows), dtype=np.float32),
            (rows, cols)
        ),
        shape=(len(sentence_ls), M)
    )

    # ICD co-occurrence matrix
    C = (B_mat.T @ B_mat).tocoo()

    total_pairs = float(C.data.sum())

    if total_pairs <= 0:
        raise ValueError("No ICD co-occurrence pairs found.")

    word_freq = np.asarray(
        C.sum(axis=1)
    ).flatten()

    denom = (
        word_freq[C.row] * word_freq[C.col] + 1e-8
    )

    pmi = np.log(
        (C.data * total_pairs) / denom + 1e-8
    ) - np.log(float(k_neg))

    sppmi = np.maximum(pmi, 0.0)

    SPPMI = csr_matrix(
        (sppmi, (C.row, C.col)),
        shape=(M, M)
    )

    # Handle small vocabulary
    if M == 1:
        embedding = np.zeros((1, dim), dtype=np.float32)

    else:
        n_components = min(dim, M - 1)

        svd = TruncatedSVD(
            n_components=n_components,
            random_state=random_state
        )

        U = svd.fit_transform(SPPMI)

        sigma_sqrt = np.sqrt(
            svd.singular_values_ + 1e-8
        )

        embedding = U / sigma_sqrt

        # Pad to the requested dimension
        if n_components < dim:
            embedding = np.pad(
                embedding,
                ((0, 0), (0, dim - n_components))
            )

        embedding = embedding.astype(np.float32)

        embedding /= np.std(embedding) + 1e-8

    np.savetxt(
        emb_file,
        embedding,
        delimiter=",",
        fmt="%.6f"
    )

    with open(names_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(vocab)

    print("Generated embedding shape:", embedding.shape)

    return embedding, embedding, word_index


# ---------------------------------------------------------
# 3. LOAD EXISTING EMBEDDINGS
# ---------------------------------------------------------

def read_embeddings_and_names(
    embeddings_root="../data_temp",
    sentence_ls=None,
    dim=100
):

    embeddings_root = _resolve_embeddings_root(
        embeddings_root
    )

    emb_file = os.path.join(
        embeddings_root, "sgns_embedding.csv"
    )

    names_file = os.path.join(
        embeddings_root, "sgns_row_names.csv"
    )

    if not (
        os.path.exists(emb_file)
        and os.path.exists(names_file)
    ):
        if sentence_ls is None:
            raise FileNotFoundError(
                "SGNS embedding files not found."
            )

        return generate_sgns_embeddings(
            sentence_ls,
            embeddings_root,
            dim=dim
        )

    embedding = np.genfromtxt(
        emb_file,
        delimiter=",",
        dtype=np.float32
    )

    embedding = np.atleast_2d(embedding)

    with open(names_file, "r") as f:
        reader = csv.reader(f)
        embedding_names = next(reader)

    word_index = {
        code: i
        for i, code in enumerate(embedding_names)
    }

    if embedding.shape[0] != len(embedding_names):
        raise ValueError(
            "Embedding rows and ICD vocabulary do not match."
        )

    print("Loaded embedding shape:", embedding.shape)

    return embedding, embedding.copy(), word_index


# ---------------------------------------------------------
# 4. POOLING METHODS
# ---------------------------------------------------------

def Global_Average_embeddings(
    word_index,
    select_embeddings,
    sentence_ls
):

    pooling_embeddings = []

    for sentence in sentence_ls:

        indices = [
            word_index[code]
            for code in sentence
            if code in word_index
        ]

        if len(indices) > 0:
            vector = np.mean(
                select_embeddings[indices],
                axis=0
            )
        else:
            vector = np.zeros(
                select_embeddings.shape[1],
                dtype=np.float32
            )

        pooling_embeddings.append(vector)

    return np.stack(
        pooling_embeddings,
        axis=0
    ).astype(np.float32)


def Index_Tensor_embeddings(word_index, sentence_ls):

    unique_lists = []
    max_len = 1

    for sentence in sentence_ls:

        indices = list(dict.fromkeys(
            word_index[code]
            for code in sentence
            if code in word_index
        ))

        unique_lists.append(indices)
        max_len = max(max_len, len(indices))

    idx_mat = np.full(
        (len(sentence_ls), max_len),
        -1,
        dtype=np.int32
    )

    for i, indices in enumerate(unique_lists):

        if indices:
            idx_mat[i, :len(indices)] = indices

    return idx_mat


# ---------------------------------------------------------
# 5. MAIN DATA LOADER
# ---------------------------------------------------------

def load_data_main(
    pooling_methods="attention",
    save_file=False,
    time_unit="days",
    csv_path=None,
    embeddings_root="../data_temp"
):

    if csv_path is None:
        csv_path = _resolve_csv_path()

    df = pd.read_csv(csv_path)

    # Required columns
    required_columns = [
        "subject_id",
        "label",
        "first48h_BP_mean",
        "first48h_HeartRate_mean",
        "first48h_CHLOR",
        "first48h_SOD"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Sort chronologically
    if "admittime" in df.columns:
        df["admittime"] = pd.to_datetime(
            df["admittime"],
            errors="coerce"
        )

        df = df.sort_values(
            ["subject_id", "admittime"],
            kind="stable"
        ).reset_index(drop=True)

    # ICD code parsing
    code_col = (
        "icd_codes"
        if "icd_codes" in df.columns
        else "icd_code_str"
    )

    if code_col not in df.columns:
        raise ValueError("No ICD code column found.")

    raw_sentences = [
        parse_icd_codes(value)
        for value in df[code_col]
    ]

    first_sentence_ls = []

    for sentence in raw_sentences:

        filtered = [
            code for code in sentence
            if not (
                code.startswith("Z95")
                or code.startswith("Z94")
                or code.startswith("Z98")
                or code in HT_code
            )
        ]

        # Keep original codes if filtering removes all codes
        if not filtered:
            filtered = sentence

        first_sentence_ls.append(filtered)

    print(
        "Average ICD codes per admission:",
        round(
            np.mean([
                len(sentence)
                for sentence in first_sentence_ls
            ]),
            2
        )
    )

    print("Number of admissions:", len(df))

    # Time interval
    if "time_elapse_days" in df.columns:

        time_elapse = pd.to_numeric(
            df["time_elapse_days"],
            errors="coerce"
        ).to_numpy(dtype=np.float32,copy=True)

    else:

        if not {
            "admittime", "next_admittime"
        }.issubset(df.columns):
            raise ValueError(
                "Cannot calculate time interval: "
                "admittime or next_admittime is missing."
            )

        next_admittime = pd.to_datetime(
            df["next_admittime"],
            errors="coerce"
        )

        time_elapse = (
            next_admittime - df["admittime"]
        ).dt.total_seconds().to_numpy(
            dtype=np.float32,copy=True
        ) / 86400.0

    if time_unit == "months":
        time_elapse = np.round(
            time_elapse / 30.0,
            1
        )
    elif time_unit != "days":
        raise ValueError(
            "time_unit must be 'days' or 'months'."
        )

    # Embeddings
    full_embeddings, select_embeddings, word_index = (
        read_embeddings_and_names(
            embeddings_root=embeddings_root,
            sentence_ls=first_sentence_ls,
            dim=100
        )
    )

    if pooling_methods == "global_average":

        main_features = Global_Average_embeddings(
            word_index,
            select_embeddings,
            first_sentence_ls
        )

    elif pooling_methods == "attention":

        main_features = Index_Tensor_embeddings(
            word_index,
            first_sentence_ls
        )

    else:
        raise ValueError(
            f"Unsupported pooling method: {pooling_methods}"
        )

    # Clinical features
    clinical_columns = [
        "first48h_BP_mean",
        "first48h_HeartRate_mean",
        "first48h_CHLOR",
        "first48h_SOD"
    ]

    lab_df = df[clinical_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Keep missing values here.
    # Imputation must be fitted on training data only.
    lab_features = lab_df.to_numpy(
        dtype=np.float32,copy=True
    )

    lab_features[~np.isfinite(lab_features)] = np.nan

    # Labels and patient IDs
    patient_ID = df["subject_id"].to_numpy(
        dtype=np.int64,copy=True
    )

    labels = pd.to_numeric(
        df["label"],
        errors="raise"
    ).to_numpy(dtype=np.int64,copy=True)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(
            "Labels must contain only 0 and 1."
        )

    print("\n========== DATA SUMMARY ==========")
    print("Admissions:", len(df))
    print("Unique patients:", len(np.unique(patient_ID)))
    print("Main features:", main_features.shape)
    print("Lab features:", lab_features.shape)
    print("Time intervals:", time_elapse.shape)
    print("Positive labels:", np.sum(labels == 1))
    print("Negative labels:", np.sum(labels == 0))
    print("Missing clinical values:", np.isnan(lab_features).sum())
    print("==================================")

    dataset = {
        "main_features": main_features,
        "embeddings": full_embeddings,
        "word_index": word_index,
        "code_num": full_embeddings.shape[0],
        "lab_features": lab_features,
        "lab_feature_names": clinical_columns,
        "time_elapse": time_elapse,
        "labels": labels,
        "patient_ID": patient_ID,

        # Keep these for chronological sequence construction
        "hadm_id": (
            df["hadm_id"].to_numpy()
            if "hadm_id" in df.columns else None
        ),
        "admittime": (
            df["admittime"].to_numpy()
            if "admittime" in df.columns else None
        )
    }

    if save_file:

        emb_dir = _resolve_embeddings_root(
            embeddings_root
        )

        os.makedirs(emb_dir, exist_ok=True)

        np.save(
            os.path.join(
                emb_dir,
                f"MLP_EHR_dict_{pooling_methods}.npy"
            ),
            dataset,
            allow_pickle=True
        )

    return dataset


# ---------------------------------------------------------
# 6. IMPUTE LAB FEATURES AFTER TRAIN/TEST SPLIT
# ---------------------------------------------------------

def prepare_lab_features(dataset, train_idx, eval_idx):

    """
    Fit median imputation on training data only.

    Returns:
        train_lab: imputed training features
        eval_lab: imputed evaluation features
        medians: medians learned from training data
    """

    lab = dataset["lab_features"].copy()

    train_lab = lab[train_idx].copy()
    eval_lab = lab[eval_idx].copy()

    medians = np.nanmedian(
        train_lab,
        axis=0
    )

    # If a feature is entirely missing in training data,
    # use 0 rather than generating NaN.
    medians = np.where(
        np.isfinite(medians),
        medians,
        0.0
    )

    train_lab = np.where(
        np.isnan(train_lab),
        medians,
        train_lab
    )

    eval_lab = np.where(
        np.isnan(eval_lab),
        medians,
        eval_lab
    )

    return (
        train_lab.astype(np.float32),
        eval_lab.astype(np.float32),
        medians.astype(np.float32)
    )


if __name__ == "__main__":

    dataset = load_data_main(
        pooling_methods="attention",
        save_file=False
    )
