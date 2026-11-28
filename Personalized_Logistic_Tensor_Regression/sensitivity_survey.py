"""
Personalized_Logistic_Tensor_Regression/sensitivity_survey.py
Khảo sát độ nhạy siêu tham số (One-at-a-Time Sensitivity Analysis) cho Adaptive PLTR.
CHỈ đánh giá trên tập Validation (khóa chặt tập Test, không rò rỉ dữ liệu)
để quyết định có cần tối ưu bằng Optuna hay không.
"""

import os
import sys
import time
import pandas as pd

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_STD_DIR = os.path.abspath(os.path.join(_CURR_DIR, "..", "Standard_Logistic_Tensor_Regression"))

# Ưu tiên thư mục hiện tại để import đúng trainer.py của Personalized,
# sau đó mới tìm load_data.py và utils.py bên Standard.
if _CURR_DIR not in sys.path:
    sys.path.insert(0, _CURR_DIR)
if _STD_DIR not in sys.path:
    sys.path.append(_STD_DIR)

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)
from trainer import AdaptivePersonalizedLTR


if __name__ == "__main__":
    t0 = time.time()
    random_state = 1995

    dataset = load_data_main(
        pooling_methods="attention",
        time_unit="days",
        embeddings_root="../data_temp",
    )
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(
        dataset["main_features"], dataset["patient_ID"], emb
    )

    # Tách Train / Val / Test theo bệnh nhân; khóa chặt tập Test không dùng khi khảo sát
    tr_m, va_m, te_m = get_patient_wise_single_split(
        dataset["patient_ID"],
        dataset["labels"],
        test_size=0.20,
        val_size=0.15,
        random_state=random_state,
    )
    full_splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
    val_only_splits = {
        "train": full_splits["train"],
        "val": full_splits["val"],
        "test": full_splits["val"],  # Chỉ chấm điểm trên Val
    }
    scaler_dim = full_splits["train"]["sc"].shape[1]

    # Cấu hình mặc định (Baseline Config)
    base_cfg = {
        "lr": 3e-3,
        "tau": 1.0,
        "focal_gamma": 2.0,
        "regu_delta": 1e-3,
        "rank_r": 2,
        "hyper_hidden": 16,
    }

    # Không gian xoay từng tham số độc lập (đã mở rộng lr lên 2e-2)
    sweep_plan = {
        "lr":          [1e-3, 3e-3, 5e-3, 1e-2, 2e-2],
        "tau":         [0.0, 0.5, 1.0, 1.5],
        "focal_gamma": [0.0, 1.0, 2.0],
        "regu_delta":  [1e-4, 1e-3, 1e-2, 1e-1],
        "rank_r":      [1, 2, 4],
    }

    rows = []
    print("\n=== BAT DAU KHAO SAT DO NHAY SIEU THAM SO: ADAPTIVE PLTR (TAP VAL) ===")

    def run_cfg(param_name, param_val, cfg):
        model = AdaptivePersonalizedLTR(
            emb,
            scaler_dim=scaler_dim,
            rank_r=cfg["rank_r"],
            hyper_hidden=cfg["hyper_hidden"],
        )
        _, metrics, _, _, _ = train_ltr_model(
            model,
            val_only_splits,
            is_improved=True,
            lr=cfg["lr"],
            tau=cfg["tau"],
            focal_gamma=cfg["focal_gamma"],
            regu_delta=cfg["regu_delta"],
            max_epochs=30,
            patience=7,
            seed=random_state,
        )
        row = {
            "Param": param_name,
            "Value": str(param_val),
            "Val_AUROC": metrics["AUROC"],
            "Val_AUPRC": metrics["AUPRC"],
            "Val_F1": metrics["F1"],
            "Val_Brier": metrics["Brier"],
            "Val_ECE": metrics["ECE"],
            "Max_Prob": metrics["Max_Prob"],
            "Mean_Gamma": metrics["Mean_Gamma"],
        }
        print(
            f"  [{param_name:11s} = {str(param_val):10s}] "
            f"Val AUPRC: {row['Val_AUPRC']:.4f} | AUROC: {row['Val_AUROC']:.4f} "
            f"| F1: {row['Val_F1']:.4f} | ECE: {row['Val_ECE']:.4f} | Gamma: {row['Mean_Gamma']:.3f}"
        )
        return row

    base_cache = run_cfg("BASELINE", "default", base_cfg)
    rows.append(base_cache)

    summary_verdicts = []
    for param, values in sweep_plan.items():
        print(f"\n--- Xoay tham so: {param} (mac dinh = {base_cfg[param]}) ---")
        group_rows = []
        for val in values:
            if val == base_cfg[param]:
                r = dict(base_cache, Param=param, Value=f"{val} (def)")
                print(
                    f"  [{param:11s} = {str(val) + ' (def)':10s}] "
                    f"Val AUPRC: {r['Val_AUPRC']:.4f} | AUROC: {r['Val_AUROC']:.4f} "
                    f"| F1: {r['Val_F1']:.4f} | ECE: {r['Val_ECE']:.4f} | Gamma: {r['Mean_Gamma']:.3f} (moc)"
                )
            else:
                cfg = dict(base_cfg)
                cfg[param] = val
                r = run_cfg(param, val, cfg)
            rows.append(r)
            group_rows.append(r)

        auprcs = [x["Val_AUPRC"] for x in group_rows]
        eces = [x["Val_ECE"] for x in group_rows]
        best_r = max(group_rows, key=lambda x: x["Val_AUPRC"])
        delta_auprc = max(auprcs) - min(auprcs)
        delta_ece = max(eces) - min(eces)

        if delta_auprc >= 0.015 or delta_ece >= 0.02:
            verdict = "NHAY CAO -> Nen dua vao Optuna"
        elif delta_auprc >= 0.005:
            verdict = "NHAY VUA -> Can nhac tinh chinh"
        else:
            verdict = "ON DINH -> Giu mac dinh"

        summary_verdicts.append({
            "Param": param,
            "Best_Val": best_r["Value"],
            "Best_Val_AUPRC": best_r["Val_AUPRC"],
            "Delta_AUPRC": delta_auprc,
            "Delta_ECE": delta_ece,
            "Khuyen_Nghi": verdict,
        })

    df_detail = pd.DataFrame(rows)
    df_verdict = pd.DataFrame(summary_verdicts)

    print("\n" + "=" * 110)
    print("BANG TONG HOP DO NHAY SIEU THAM SO: ADAPTIVE PLTR (DE QUYET DINH OPTUNA)")
    print("=" * 110)
    print(df_verdict.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    out_dir = os.path.join(_CURR_DIR, "results_survey")
    os.makedirs(out_dir, exist_ok=True)
    df_detail.to_csv(os.path.join(out_dir, "personalized_sensitivity_detail.csv"), index=False)
    df_verdict.to_csv(os.path.join(out_dir, "personalized_sensitivity_verdict.csv"), index=False)
    print(f"\n>>> Hoan tat sau {time.time() - t0:.1f}s. File luu tai: {out_dir}")