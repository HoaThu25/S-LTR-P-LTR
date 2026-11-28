"""
Standard_Logistic_Tensor_Regression/main_cv.py
Chạy 5-Fold Patient-Wise Cross-Validation cho bản Tập thể:
  1. Standard LTR (Gốc) vs. 3. Standard LTR (Cải tiến)
"""

import os
import pandas as pd

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_cv_folds,
    prepare_fold_splits,
    train_ltr_model,
    format_cv_summary,
)
from trainer import OriginalStandardLTR, ImprovedStandardLTR


if __name__ == "__main__":
    n_splits = 5
    random_state = 1995

    dataset = load_data_main(pooling_methods="attention", time_unit="days", embeddings_root="../data_temp")
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)
    folds = get_patient_wise_cv_folds(dataset["patient_ID"], dataset["labels"], n_splits=n_splits, random_state=random_state)

    model_specs = [
        ("1. Standard LTR (GOC)",      lambda: OriginalStandardLTR(emb), False, 5e-3),
        ("3. Standard LTR (CAI TIEN)", lambda: ImprovedStandardLTR(emb), True,  3e-3),
    ]

    all_fold_rows = []
    for fold_idx, (tr_m, va_m, te_m) in enumerate(folds, 1):
        print(f"\n--- FOLD {fold_idx}/{n_splits} ---")
        splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
        for name, build_fn, is_imp, lr in model_specs:
            _, metrics, _, _, _ = train_ltr_model(
                build_fn(), splits, is_improved=is_imp, lr=lr, seed=random_state + fold_idx
            )
            metrics["Fold"] = fold_idx
            metrics["Model"] = name
            all_fold_rows.append(metrics)
            print(
                f"  [{name:28s}] AUROC: {metrics['AUROC']:.4f} | AUPRC: {metrics['AUPRC']:.4f} "
                f"| F1: {metrics['F1']:.4f} | ECE: {metrics['ECE']:.4f}"
            )

    df_folds = pd.DataFrame(all_fold_rows)
    df_summary = format_cv_summary(df_folds, [m[0] for m in model_specs])

    print("\n" + "=" * 115)
    print(f"KET QUA {n_splits}-FOLD CV: STANDARD LTR (GOC vs. CAI TIEN)")
    print("=" * 115)
    print(df_summary.to_string(index=False))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_cv")
    os.makedirs(out_dir, exist_ok=True)
    df_folds.to_csv(os.path.join(out_dir, "standard_cv_folds.csv"), index=False)
    df_summary.to_csv(os.path.join(out_dir, "standard_cv_summary.csv"), index=False)
    print(f"\n>>> Da luu ket qua Standard CV tai: {out_dir}")