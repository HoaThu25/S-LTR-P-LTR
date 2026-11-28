"""
utils.py - Shared utilities for Standard & Personalized LTR
Includes: causal history, patient-wise 5-fold CV, train-only preprocessing,
unified training loop (Original Weighted CE vs. Prior-Adjusted Focal Loss),
and Q1 evaluation metrics (AUROC, AUPRC, F1, Brier, ECE).
"""

import math
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
from sklearn import preprocessing
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    brier_score_loss,
    confusion_matrix,
)

from load_data import prepare_lab_features

try:
    from load_data import prepare_time_features
except ImportError:
    def prepare_time_features(dataset, train_idx, eval_idx, clamp_non_negative=True):
        tm = dataset["time_elapse"]
        train_tm = tm[train_idx].copy()
        eval_tm = tm[eval_idx].copy()
        med = float(np.nanmedian(train_tm))
        if not np.isfinite(med):
            med = 0.0
        train_tm = np.where(np.isnan(train_tm), med, train_tm)
        eval_tm = np.where(np.isnan(eval_tm), med, eval_tm)
        if clamp_non_negative:
            train_tm = np.maximum(train_tm, 0.0)
            eval_tm = np.maximum(eval_tm, 0.0)
        return train_tm.astype(np.float32), eval_tm.astype(np.float32), np.float32(med)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# 1. POSITIONAL ENCODING (BẢN GỐC) & LỊCH SỬ NHÂN QUẢ
# ---------------------------------------------------------
def positional_encoding_torch(t, d_model, n=10000.0):
    """Sin/Cos positional encoding dùng trong mô hình gốc."""
    pos = t.unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=t.device, dtype=torch.float32)
        * (-math.log(n) / d_model)
    )
    pe = torch.zeros((t.shape[0], d_model), device=t.device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div_term)
    pe[:, 1::2] = torch.cos(pos * div_term[: pe[:, 1::2].shape[1]])
    return pe


def compute_causal_history(main_features, patient_ID, embeddings):
    """
    Tính lịch sử nhân quả nghiêm ngặt (Strictly Causal History):
      - n_visits[k]: số lần khám tích lũy tính đến lượt k (1, 2, 3, ...).
      - c_hist[k]  : trung bình embedding mã ICD của các lần khám TRƯỚC ĐÓ (1..t-1).
                     Ở lần khám đầu (t=1), c_hist = vector 0.
    """
    N = main_features.shape[0]
    D = embeddings.shape[1]
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.maximum(norms, 1e-8)

    n_visits = np.zeros(N, dtype=np.float32)
    c_hist = np.zeros((N, D), dtype=np.float32)
    pat_count, pat_sum = {}, {}

    for k in range(N):
        pid = int(patient_ID[k])
        prior_cnt = pat_count.get(pid, 0)
        n_visits[k] = float(prior_cnt + 1)

        if prior_cnt > 0:
            c_hist[k] = pat_sum[pid] / float(prior_cnt)

        row = main_features[k]
        valid_idx = row[row >= 0]
        if len(valid_idx) > 0:
            visit_emb = emb_norm[valid_idx].mean(axis=0)
        else:
            visit_emb = np.zeros(D, dtype=np.float32)

        pat_count[pid] = prior_cnt + 1
        pat_sum[pid] = pat_sum[pid] + visit_emb if pid in pat_sum else visit_emb.copy()

    return n_visits, c_hist


# ---------------------------------------------------------
# 2. CHIA TẬP THEO BỆNH NHÂN (SINGLE SPLIT & K-FOLD CV)
# ---------------------------------------------------------
def get_patient_wise_single_split(patient_ID, labels, test_size=0.20, val_size=0.15, random_state=1995):
    uniq_pats = np.unique(patient_ID)
    pat_labels = np.array(
        [1 if np.any(labels[patient_ID == p] == 1) else 0 for p in uniq_pats],
        dtype=np.int64,
    )

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tv_idx, te_idx = next(sss1.split(uniq_pats, pat_labels))
    tv_pats, tv_plabels, te_pats = uniq_pats[tv_idx], pat_labels[tv_idx], uniq_pats[te_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    tr_idx, va_idx = next(sss2.split(tv_pats, tv_plabels))
    tr_pats, va_pats = tv_pats[tr_idx], tv_pats[va_idx]

    return (
        np.isin(patient_ID, tr_pats),
        np.isin(patient_ID, va_pats),
        np.isin(patient_ID, te_pats),
    )


def get_patient_wise_cv_folds(patient_ID, labels, n_splits=5, val_size=0.15, random_state=1995):
    """Tạo K fold phân tầng theo patient_ID; mỗi fold tự tách Val nội bộ từ Train."""
    uniq_pats = np.unique(patient_ID)
    pat_labels = np.array(
        [1 if np.any(labels[patient_ID == p] == 1) else 0 for p in uniq_pats],
        dtype=np.int64,
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for fold_idx, (tv_idx, te_idx) in enumerate(skf.split(uniq_pats, pat_labels)):
        tv_pats, tv_plabels = uniq_pats[tv_idx], pat_labels[tv_idx]
        te_pats = uniq_pats[te_idx]

        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state + fold_idx)
        tr_idx, va_idx = next(sss.split(tv_pats, tv_plabels))
        tr_pats, va_pats = tv_pats[tr_idx], tv_pats[va_idx]

        folds.append((
            np.isin(patient_ID, tr_pats),
            np.isin(patient_ID, va_pats),
            np.isin(patient_ID, te_pats),
        ))
    return folds


def prepare_fold_splits(dataset, n_visits, c_hist, tr_mask, va_mask, te_mask):
    """Điền khuyết và chuẩn hóa CHỈ fit trên tập Train (chống rò rỉ dữ liệu)."""
    X = dataset["main_features"]
    y = dataset["labels"]
    pid = dataset["patient_ID"]

    lab_tr, lab_va, _ = prepare_lab_features(dataset, tr_mask, va_mask)
    _, lab_te, _ = prepare_lab_features(dataset, tr_mask, te_mask)
    lab_sc = preprocessing.StandardScaler().fit(lab_tr)

    tm_tr, tm_va, _ = prepare_time_features(dataset, tr_mask, va_mask, clamp_non_negative=True)
    _, tm_te, _ = prepare_time_features(dataset, tr_mask, te_mask, clamp_non_negative=True)
    tm_sc = preprocessing.StandardScaler().fit(tm_tr.reshape(-1, 1))

    return {
        "train": {
            "X": X[tr_mask], "sc": lab_sc.transform(lab_tr),
            "tm_raw": tm_tr, "tm_sc": tm_sc.transform(tm_tr.reshape(-1, 1)).flatten(),
            "nv": n_visits[tr_mask], "ch": c_hist[tr_mask], "y": y[tr_mask], "pat": pid[tr_mask],
        },
        "val": {
            "X": X[va_mask], "sc": lab_sc.transform(lab_va),
            "tm_raw": tm_va, "tm_sc": tm_sc.transform(tm_va.reshape(-1, 1)).flatten(),
            "nv": n_visits[va_mask], "ch": c_hist[va_mask], "y": y[va_mask], "pat": pid[va_mask],
        },
        "test": {
            "X": X[te_mask], "sc": lab_sc.transform(lab_te),
            "tm_raw": tm_te, "tm_sc": tm_sc.transform(tm_te.reshape(-1, 1)).flatten(),
            "nv": n_visits[te_mask], "ch": c_hist[te_mask], "y": y[te_mask], "pat": pid[te_mask],
        },
    }


def make_loader(split_dict, batch_size=128, shuffle=False):
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(split_dict["X"]).long(),
        torch.from_numpy(split_dict["sc"]).float(),
        torch.from_numpy(split_dict["tm_raw"]).float(),
        torch.from_numpy(split_dict["tm_sc"]).float(),
        torch.from_numpy(split_dict["nv"]).float(),
        torch.from_numpy(split_dict["ch"]).float(),
        torch.from_numpy(split_dict["y"]).long(),
    )
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------
# 3. CHỈ SỐ ĐÁNH GIÁ & VÒNG LẶP HUẤN LUYỆN DÙNG CHUNG
# ---------------------------------------------------------
def compute_ece(y_true, probs_pos, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (probs_pos >= bins[i]) & (probs_pos < bins[i + 1])
        else:
            mask = (probs_pos >= bins[i]) & (probs_pos <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(probs_pos[mask]))
    return float(ece)


def find_best_f1_threshold(y_val, probs_val):
    thresholds = np.unique(np.concatenate([
        np.linspace(0.01, 0.95, 189),
        np.quantile(probs_val, np.linspace(0.50, 0.995, 50)),
    ]))
    best_thr, best_f1 = 0.5, -1.0
    for thr in thresholds:
        f1 = f1_score(y_val, (probs_val >= thr).astype(np.int64), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def evaluate_metrics(y_true, probs_pos, threshold):
    preds = (probs_pos >= threshold).astype(np.int64)
    auroc = roc_auc_score(y_true, probs_pos) if len(np.unique(y_true)) > 1 else 0.0
    auprc = average_precision_score(y_true, probs_pos) if len(np.unique(y_true)) > 1 else 0.0
    f1 = f1_score(y_true, preds, zero_division=0)
    brier = brier_score_loss(y_true, probs_pos)
    ece = compute_ece(y_true, probs_pos, n_bins=10)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "F1": f1,
        "Recall": tp / max(1, tp + fn),
        "Precision": tp / max(1, tp + fp),
        "Specificity": tn / max(1, tn + fp),
        "Brier": brier,
        "ECE": ece,
        "Max_Prob": float(np.max(probs_pos)),
    }


def train_ltr_model(
    model,
    splits,
    is_improved=False,
    lr=3e-3,
    batch_size=128,
    max_epochs=30,
    patience=7,
    tau=1.0,
    focal_gamma=2.0,
    regu_orig=0.01,
    regu_delta=1e-3,
    seed=1995,
):
    """
    Hàm huấn luyện thống nhất cho cả 4 mô hình:
      - is_improved=False: Weighted Cross-Entropy gốc + L1 regularization
      - is_improved=True : Prior-Adjusted Focal Loss + L2 delta_v + AdamW + CosineLR
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)

    tr_loader = make_loader(splits["train"], batch_size=batch_size, shuffle=True)
    va_loader = make_loader(splits["val"], batch_size=512, shuffle=False)
    te_loader = make_loader(splits["test"], batch_size=512, shuffle=False)

    y_tr = splits["train"]["y"]
    pos_rate = float(np.mean(y_tr == 1))
    pos_ratio = float(np.sum(y_tr == 0)) / max(1.0, float(np.sum(y_tr == 1)))

    w_ce = torch.tensor([1.0, min(23.0, pos_ratio)], dtype=torch.float32, device=device)
    criterion_orig = nn.CrossEntropyLoss(weight=w_ce)
    log_prior = torch.log(
        torch.tensor([1.0 - pos_rate, pos_rate], dtype=torch.float32, device=device).clamp(min=1e-8)
    )

    optimizer = (
        optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        if is_improved
        else optim.Adam(model.parameters(), lr=lr)
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_auprc, best_state, no_imp = -1.0, None, 0

    @torch.no_grad()
    def predict_probs(loader):
        model.eval()
        p_ls, g_ls, y_ls = [], [], []
        for bx, bsc, btr, bts, bnv, bch, by in loader:
            bx, bsc, btr, bts, bnv, bch = [z.to(device) for z in (bx, bsc, btr, bts, bnv, bch)]
            logits, _, gamma = model(bx, bsc, btr, bts, bnv, bch)
            probs = (
                F.softmax(logits + tau * log_prior, dim=1)[:, 1]
                if is_improved
                else F.softmax(logits, dim=1)[:, 1]
            )
            p_ls.append(probs.cpu().numpy())
            g_ls.append(gamma.squeeze(-1).cpu().numpy())
            y_ls.append(by.numpy())
        return np.concatenate(p_ls), np.concatenate(g_ls), np.concatenate(y_ls)

    for _ in range(1, max_epochs + 1):
        model.train()
        for bx, bsc, btr, bts, bnv, bch, by in tr_loader:
            bx, bsc, btr, bts, bnv, bch, by = [z.to(device) for z in (bx, bsc, btr, bts, bnv, bch, by)]
            optimizer.zero_grad()
            logits, aux, _ = model(bx, bsc, btr, bts, bnv, bch)

            if is_improved:
                ce = F.cross_entropy(logits + tau * log_prior, by, reduction="none")
                loss = (((1.0 - torch.exp(-ce)) ** focal_gamma) * ce).mean() + regu_delta * (aux ** 2).mean()
            else:
                loss = criterion_orig(logits, by) + regu_orig * torch.mean(torch.abs(aux))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        scheduler.step()
        va_probs, _, va_y = predict_probs(va_loader)
        va_auprc = average_precision_score(va_y, va_probs)

        if va_auprc > best_auprc:
            best_auprc = va_auprc
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break

    model.load_state_dict(best_state)
    va_probs, _, va_y = predict_probs(va_loader)
    best_thr = find_best_f1_threshold(va_y, va_probs)

    te_probs, te_gammas, te_y = predict_probs(te_loader)
    metrics = evaluate_metrics(te_y, te_probs, threshold=best_thr)
    metrics["Mean_Gamma"] = float(np.mean(te_gammas))

    return model, metrics, te_probs, te_gammas, log_prior


def format_cv_summary(fold_df, model_order):
    """Tổng hợp Mean ± Std qua các fold cho bảng kết quả bài báo."""
    metric_cols = ["AUROC", "AUPRC", "F1", "Recall", "Precision", "Brier", "ECE", "Max_Prob", "Mean_Gamma"]
    summary_rows = []
    for name in model_order:
        sub = fold_df[fold_df["Model"] == name]
        row = {"Model": name}
        for col in metric_cols:
            row[col] = f"{sub[col].mean():.4f} ± {sub[col].std(ddof=0):.4f}"
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)