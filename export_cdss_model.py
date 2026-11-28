"""
export_cdss_model.py
Train chốt AdaptivePersonalizedLTR (cấu hình đã hiệu chuẩn ECE ~ 0.004)
và đóng gói toàn bộ model + scaler + vocab + ngưỡng lâm sàng vào cdss_artifact.pt
để dashboard.py nạp và suy luận thời gian thực.
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parent
STD_DIR = PROJECT_ROOT / "Standard_Logistic_Tensor_Regression"
PERS_DIR = PROJECT_ROOT / "Personalized_Logistic_Tensor_Regression"

if str(PERS_DIR) not in sys.path:
    sys.path.insert(0, str(PERS_DIR))
if str(STD_DIR) not in sys.path:
    sys.path.append(str(STD_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)
from trainer import AdaptivePersonalizedLTR
from xai_engine import predict_probs_batch


def _pick_key(d, candidates):
    for k in candidates:
        if k in d:
            return d[k]
    return None


def _unpack_split(split_dict, emb_dim):
    """Tự động nhận diện đúng 6 trường (x, sc, t, y, nv, ch) bất kể tên khóa trong utils.py."""
    x = _pick_key(
        split_dict,
        ("x", "X", "mf", "f", "main", "main_feat", "main_features", "feat", "feats", "features", "codes", "data", "x_idx"),
    )
    if x is None:
        for v in split_dict.values():
            arr = np.asarray(v)
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
                x = arr
                break

    sc = _pick_key(split_dict, ("sc", "scaler", "scaler_data", "scaler_features", "labs", "lab"))
    t = _pick_key(split_dict, ("tm_raw", "t", "tm", "tm_sc", "te", "dt", "time", "elapse", "time_e", "t_elapse", "time_elapse", "time_feats"))
    y = _pick_key(split_dict, ("y", "Y", "label", "labels", "target"))
    if y is None:
        for v in split_dict.values():
            arr = np.asarray(v)
            if arr.ndim == 1 and set(np.unique(arr)).issubset({0, 1}):
                y = arr
                break

    nv = _pick_key(split_dict, ("nv", "n_prev", "n_visit", "n_visits", "num_visits", "visits"))
    ch = _pick_key(split_dict, ("ch", "c_hist", "hist", "history"))
    if ch is None:
        for v in split_dict.values():
            arr = np.asarray(v)
            if arr.ndim == 2 and arr.shape[1] == emb_dim and np.issubdtype(arr.dtype, np.floating):
                ch = arr
                break

    missing = [name for name, val in [("x", x), ("sc", sc), ("t", t), ("y", y), ("nv", nv), ("ch", ch)] if val is None]
    if missing:
        debug_info = {k: (np.shape(v), str(np.asarray(v).dtype)) for k, v in split_dict.items()}
        raise KeyError(f"Khong tim thay truong {missing} trong split. Cac key hien co: {debug_info}")

    return np.asarray(x), np.asarray(sc), np.asarray(t), np.asarray(y), np.asarray(nv), np.asarray(ch)


def _infer_scaler_metadata(dataset, df, tr_mask, n_sc_cols):
    """Tự khớp tên cột và tính thống kê chuẩn hóa đúng trên tập Train (không rò rỉ)."""
    raw_sc = None
    for k in ("scaler_features", "scaler_data", "scaler", "lab_features", "clinical_features"):
        if k in dataset and dataset[k] is not None:
            raw_sc = np.asarray(dataset[k], dtype=np.float32)
            break

    col_names = None
    for k in ("scaler_cols", "scaler_names", "lab_names"):
        if k in dataset and dataset[k] is not None and len(dataset[k]) == n_sc_cols:
            col_names = list(dataset[k])
            break

    if col_names is None and raw_sc is not None and len(df) == len(raw_sc):
        matched = []
        cand_map = {}
        for c in df.columns:
            if c in ("subject_id", "hadm_id", "icd_codes", "label"):
                continue
            if c == "gender":
                cand_map[c] = (df[c].astype(str).str.upper() == "M").astype(np.float32).to_numpy()
            elif pd.api.types.is_numeric_dtype(df[c]):
                cand_map[c] = df[c].astype(np.float32).to_numpy()

        for j in range(n_sc_cols):
            col_j = raw_sc[:, j]
            found = f"Feature_{j}"
            for cname, arr in cand_map.items():
                valid = np.isfinite(col_j) & np.isfinite(arr)
                if np.any(valid) and np.allclose(col_j[valid], arr[valid], atol=1e-3, rtol=1e-3):
                    found = cname
                    break
            matched.append(found)
        col_names = matched

    if col_names is None:
        default_cols = ["first48h_BP_mean", "first48h_HeartRate_mean", "anchor_age", "gender"]
        col_names = default_cols[:n_sc_cols] + [f"Feature_{i}" for i in range(len(default_cols), n_sc_cols)]

    if raw_sc is not None:
        tr_raw = raw_sc[tr_mask]
        medians = np.nanmedian(tr_raw, axis=0).astype(np.float32)
        filled = np.where(np.isfinite(tr_raw), tr_raw, medians[None, :])
        means = np.mean(filled, axis=0).astype(np.float32)
        stds = np.std(filled, axis=0).astype(np.float32)
        stds = np.where(stds < 1e-6, 1.0, stds).astype(np.float32)
    else:
        medians = np.zeros(n_sc_cols, dtype=np.float32)
        means = np.zeros(n_sc_cols, dtype=np.float32)
        stds = np.ones(n_sc_cols, dtype=np.float32)

    return col_names, medians, means, stds


def _build_vocab_mapping(dataset, emb_rows, pad_idx):
    """Xây ánh xạ chuẩn giữa mã ICD chuỗi và chỉ số nguyên trong embedding."""
    for k in ("code_to_idx", "word_index", "code2idx"):
        if k in dataset and isinstance(dataset[k], dict) and len(dataset[k]) > 0:
            c2i = {str(k_): int(v_) for k_, v_ in dataset[k].items()}
            i2c = {v_: k_ for k_, v_ in c2i.items()}
            return c2i, i2c

    names_path = PROJECT_ROOT / "data_temp" / "sgns_row_names.csv"
    with open(names_path, "r", encoding="utf-8") as f:
        vocab = [tok.strip() for tok in f.read().strip().split(",") if tok.strip()]

    offset = 1 if (pad_idx == 0 and emb_rows == len(vocab) + 1) else 0
    c2i = {code: idx + offset for idx, code in enumerate(vocab)}
    i2c = {idx + offset: code for idx, code in enumerate(vocab)}
    return c2i, i2c


def _compute_clinical_thresholds(val_probs, val_labels):
    """Tính 2 ngưỡng phân tầng lâm sàng trên tập Validation (tránh hardcode 30%/60%)."""
    prec, rec, thrs = precision_recall_curve(val_labels, val_probs)
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    tau_high = float(thrs[best_idx])

    base_rate = float(np.mean(val_labels))
    sens_candidates = thrs[rec[:-1] >= 0.70]
    if len(sens_candidates) > 0:
        tau_low = float(sens_candidates[-1])
    else:
        tau_low = float(max(base_rate, 0.45 * tau_high))

    if tau_low >= tau_high:
        tau_low = float(0.5 * tau_high)
    return tau_low, tau_high


if __name__ == "__main__":
    seed = 1995
    os.chdir(PERS_DIR)

    print("=== 1. NAP DU LIEU MIMIC-IV & TINH LICH SU NHAN QUA ===")
    dataset = load_data_main(
        pooling_methods="attention",
        time_unit="days",
        embeddings_root=str(PROJECT_ROOT / "data_temp"),
    )
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)

    tr_m, va_m, te_m = get_patient_wise_single_split(
        dataset["patient_ID"], dataset["labels"], test_size=0.20, val_size=0.15, random_state=seed
    )
    splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
    print("Keys trong splits['train']:", list(splits["train"].keys()))

    tr_x, tr_sc, tr_t, tr_y, tr_nv, tr_ch = _unpack_split(splits["train"], emb.shape[1])
    va_x, va_sc, va_t, va_y, va_nv, va_ch = _unpack_split(splits["val"], emb.shape[1])

    scaler_dim = int(tr_sc.shape[1])
    max_len = int(tr_x.shape[1])
    pad_idx = -1 if np.any(tr_x < 0) else 0

    print("=== 2. HUAN LUYEN BAN CHOT ADAPTIVE PLTR (DA HIEU CHUAN ECE) ===")
    rank_r = 4
    hyper_hidden = 16
    model = AdaptivePersonalizedLTR(
        emb, scaler_dim=scaler_dim, rank_r=rank_r, hyper_hidden=hyper_hidden
    )
    trained_model, metrics, *_ = train_ltr_model(
        model,
        splits,
        is_improved=True,
        lr=0.028080,
        tau=0.888582,
        focal_gamma=0.0,
        regu_delta=0.005812,
        max_epochs=35,
        patience=8,
        seed=seed,
    )
    if isinstance(trained_model, torch.nn.Module):
        model = trained_model
    model.eval().cpu()

    print(
        f"Test Metrics -> AUROC: {metrics['AUROC']:.4f} | AUPRC: {metrics['AUPRC']:.4f} "
        f"| F1: {metrics['F1']:.4f} | ECE: {metrics['ECE']:.4f} | Gamma: {metrics['Mean_Gamma']:.3f}"
    )

    # Tính ngưỡng quyết định lâm sàng trên tập Validation
    val_probs = predict_probs_batch(model, va_x, va_sc, va_t, va_nv, va_ch)
    tau_low, tau_high = _compute_clinical_thresholds(val_probs, va_y)
    print(f"Nguong lam sang (Validation) -> Theo doi/Thuoc: {tau_low*100:.2f}% | Hoi chan HT/VAD: {tau_high*100:.2f}%")

    # Đọc CSV gốc để khớp cột và lưu metadata tiền xử lý
    csv_path = PROJECT_ROOT / "mimic_hf_clean.csv"
    df_csv = pd.read_csv(csv_path)
    scaler_cols, sc_medians, sc_means, sc_stds = _infer_scaler_metadata(
        dataset, df_csv, tr_m, scaler_dim
    )
    code_to_idx, idx_to_code = _build_vocab_mapping(dataset, emb.shape[0], pad_idx)

    artifact = {
        "model_state_dict": model.state_dict(),
        "embeddings": np.asarray(emb, dtype=np.float32),
        "model_cfg": {
            "scaler_dim": scaler_dim,
            "rank_r": rank_r,
            "hyper_hidden": hyper_hidden,
        },
        "max_len": max_len,
        "pad_idx": pad_idx,
        "code_to_idx": code_to_idx,
        "idx_to_code": idx_to_code,
        "scaler_cols": scaler_cols,
        "scaler_medians": sc_medians,
        "scaler_means": sc_means,
        "scaler_stds": sc_stds,
        "tau_low": tau_low,
        "tau_high": tau_high,
        "test_metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating))},
        "test_patient_ids": sorted(list(set(int(p) for p in dataset["patient_ID"][te_m]))),
    }

    out_path = PROJECT_ROOT / "cdss_artifact.pt"
    torch.save(artifact, out_path)
    print(f"\n>>> Da xuat goi CDSS thanh cong tai: {out_path}")
    print(f"    Scaler cols phat hien: {scaler_cols}")