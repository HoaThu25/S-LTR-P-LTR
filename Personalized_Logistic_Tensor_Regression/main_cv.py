"""
Personalized_Logistic_Tensor_Regression/main_cv.py
Chạy 5-Fold Patient-Wise Cross-Validation đối sánh trực diện 4 mô hình (2 x 2):
  1. Standard LTR (Gốc)
  2. Personalized LTR (Gốc)
  3. Standard LTR (Cải tiến)
  4. Adaptive PLTR (Đề xuất)
Xuất đầy đủ bảng Mean ± Std, bảng phân tầng theo số lần khám N_{i,t} và file XAI hai luồng.
"""

import os
import sys
import importlib.util
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_STD_DIR = os.path.abspath(os.path.join(_CURR_DIR, "..", "Standard_Logistic_Tensor_Regression"))
if _STD_DIR not in sys.path:
    sys.path.insert(0, _STD_DIR)

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_cv_folds,
    prepare_fold_splits,
    train_ltr_model,
    format_cv_summary,
)
from trainer import OriginalPersonalizedLTR, AdaptivePersonalizedLTR, export_dual_stream_xai


def _load_standard_trainer():
    """Import Standard_Logistic_Tensor_Regression/trainer.py mà không trùng tên với trainer.py hiện tại."""
    std_trainer_path = os.path.join(_STD_DIR, "trainer.py")
    spec = importlib.util.spec_from_file_location("std_trainer", std_trainer_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    n_splits = 5
    random_state = 1995
    std_trainer = _load_standard_trainer()

    dataset = load_data_main(pooling_methods="attention", time_unit="days", embeddings_root="../data_temp")
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)
    folds = get_patient_wise_cv_folds(dataset["patient_ID"], dataset["labels"], n_splits=n_splits, random_state=random_state)

    model_specs = [
        ("1. Standard LTR (GOC)",        lambda: std_trainer.OriginalStandardLTR(emb), False, 5e-3),
        ("2. Personalized LTR (GOC)",    lambda: OriginalPersonalizedLTR(emb),         False, 5e-3),
        ("3. Standard LTR (CAI TIEN)",   lambda: std_trainer.ImprovedStandardLTR(emb), True,  3e-3),
        ("4. Adaptive PLTR (DE XUAT)",   lambda: AdaptivePersonalizedLTR(emb),         True,  3e-3),
    ]

    all_fold_rows = []
    # Lưu toàn bộ xác suất OOF (Out-of-Fold) trên cả 100% tập dữ liệu để phân tầng theo N_{i,t}
    oof_probs = {m[0]: np.zeros(len(dataset["labels"]), dtype=np.float32) for m in model_specs}
    oof_gammas_adapt = np.zeros(len(dataset["labels"]), dtype=np.float32)

    best_adapt_pack = {"auprc": -1.0, "model": None, "splits": None, "log_prior": None}

    for fold_idx, (tr_m, va_m, te_m) in enumerate(folds, 1):
        print(f"\n==================== FOLD {fold_idx}/{n_splits} ====================")
        splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)

        for name, build_fn, is_imp, lr in model_specs:
            trained_mdl, metrics, te_probs, te_gammas, log_prior = train_ltr_model(
                build_fn(), splits, is_improved=is_imp, lr=lr, seed=random_state + fold_idx
            )
            metrics["Fold"] = fold_idx
            metrics["Model"] = name
            all_fold_rows.append(metrics)

            oof_probs[name][te_m] = te_probs
            if name.startswith("4."):
                oof_gammas_adapt[te_m] = te_gammas
                if metrics["AUPRC"] > best_adapt_pack["auprc"]:
                    best_adapt_pack = {
                        "auprc": metrics["AUPRC"],
                        "model": trained_mdl,
                        "splits": splits,
                        "log_prior": log_prior,
                    }

            print(
                f"  [{name:28s}] AUROC: {metrics['AUROC']:.4f} | AUPRC: {metrics['AUPRC']:.4f} "
                f"| F1: {metrics['F1']:.4f} | ECE: {metrics['ECE']:.4f} | Gamma: {metrics['Mean_Gamma']:.3f}"
            )

    # 1. Bảng 1: Tổng hợp 5-Fold CV (Mean ± Std)
    df_folds = pd.DataFrame(all_fold_rows)
    df_summary = format_cv_summary(df_folds, [m[0] for m in model_specs])
    print("\n" + "=" * 125)
    print(f"BANG 1 ({n_splits}-FOLD CV): DOI SANH 2x2 CHUA CAI TIEN (GOC) vs. DA CAI TIEN (MEAN ± STD)")
    print("=" * 125)
    print(df_summary.to_string(index=False))

    # 2. Bảng 2: Phân tầng AUPRC & độ mở van gamma theo số lần khám N_{i,t} trên toàn bộ OOF
    y_all = dataset["labels"]
    groups = [
        ("Moi nhap vien (N = 1)", nv == 1),
        ("Lich su ngan (N = 2-3)", (nv >= 2) & (nv <= 3)),
        ("Benh man tinh (N >= 4)", nv >= 4),
    ]
    strat_rows = []
    for g_name, g_mask in groups:
        row = {
            "Nhom_Benh_Nhan": g_name,
            "So_Luot": int(g_mask.sum()),
            "Ty_Le_Duong": float(y_all[g_mask].mean()),
        }
        for name, _, _, _ in model_specs:
            tag = name.split(".")[0] + "_" + ("GOC" if "GOC" in name else "MOI")
            row[f"AUPRC_{tag}"] = average_precision_score(y_all[g_mask], oof_probs[name][g_mask])
        row["Mean_Gamma_Adaptive"] = float(oof_gammas_adapt[g_mask].mean())
        strat_rows.append(row)

    df_strat = pd.DataFrame(strat_rows)
    print("\n" + "=" * 125)
    print("BANG 2 (OOF TOAN TAP): PHAN TANG AUPRC & DO MO VAN GAMMA THEO SO LAN TAI KHAM N_{i,t}")
    print("=" * 125)
    print(df_strat.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 3. Lưu kết quả, trọng số mô hình tốt nhất và bảng XAI hai luồng
    out_dir = os.path.join(_CURR_DIR, "results_cv")
    os.makedirs(out_dir, exist_ok=True)
    df_folds.to_csv(os.path.join(out_dir, "all4_cv_folds.csv"), index=False)
    df_summary.to_csv(os.path.join(out_dir, "table1_cv_2x2_summary.csv"), index=False)
    df_strat.to_csv(os.path.join(out_dir, "table2_oof_stratified_visits.csv"), index=False)

    torch.save(best_adapt_pack["model"].state_dict(), os.path.join(out_dir, "adaptive_pltr_best.pt"))
    xai_path = os.path.join(out_dir, "xai_dual_stream_best_fold.csv")
    df_xai = export_dual_stream_xai(
        best_adapt_pack["model"],
        best_adapt_pack["splits"]["test"],
        dataset["word_index"],
        tau=1.0,
        log_prior=best_adapt_pack["log_prior"],
        save_csv_path=xai_path,
        top_k=5,
        max_cases=50,
    )
    print(f"\n>>> Da luu toan bo ket qua 5-Fold CV & XAI tai: {out_dir}")
    print("\n--- XEM TRUOC 10 DONG XAI HAI LUONG ---")
    print(df_xai.head(10).to_string(index=False))