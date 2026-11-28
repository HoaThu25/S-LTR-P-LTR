
import os
import time
import pandas as pd

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)
from trainer import OriginalStandardLTR, ImprovedStandardLTR


def run_sweep(model_tag, build_fn, is_improved, base_cfg, sweep_plan, val_only_splits, seed=1995):
    print(f"\n================ KHAO SAT DO NHAY: {model_tag} ================")
    detail_rows, verdict_rows = [], []

    def _run_one(param_name, param_val, cfg):
        _, metrics, _, _, _ = train_ltr_model(
            build_fn(),
            val_only_splits,
            is_improved=is_improved,
            lr=cfg["lr"],
            tau=cfg.get("tau", 1.0),
            focal_gamma=cfg.get("focal_gamma", 2.0),
            regu_orig=cfg.get("regu_orig", 0.01),
            max_epochs=30,
            patience=7,
            seed=seed,
        )
        row = {
            "Model": model_tag,
            "Param": param_name,
            "Value": str(param_val),
            "Val_AUROC": metrics["AUROC"],
            "Val_AUPRC": metrics["AUPRC"],
            "Val_F1": metrics["F1"],
            "Val_Brier": metrics["Brier"],
            "Val_ECE": metrics["ECE"],
            "Max_Prob": metrics["Max_Prob"],
        }
        print(
            f"  [{param_name:11s} = {str(param_val):10s}] "
            f"Val AUPRC: {row['Val_AUPRC']:.4f} | AUROC: {row['Val_AUROC']:.4f} "
            f"| F1: {row['Val_F1']:.4f} | ECE: {row['Val_ECE']:.4f}"
        )
        return row

    base_cache = _run_one("BASELINE", "default", base_cfg)
    detail_rows.append(base_cache)

    for param, values in sweep_plan.items():
        print(f"\n--- Xoay tham so: {param} (mac dinh = {base_cfg[param]}) ---")
        group_rows = []
        for val in values:
            if val == base_cfg[param]:
                r = dict(base_cache, Param=param, Value=f"{val} (def)")
                print(
                    f"  [{param:11s} = {str(val)+' (def)':10s}] "
                    f"Val AUPRC: {r['Val_AUPRC']:.4f} | AUROC: {r['Val_AUROC']:.4f} "
                    f"| F1: {r['Val_F1']:.4f} | ECE: {r['Val_ECE']:.4f} (moc)"
                )
            else:
                cfg = dict(base_cfg)
                cfg[param] = val
                r = _run_one(param, val, cfg)
            detail_rows.append(r)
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

        verdict_rows.append({
            "Model": model_tag,
            "Param": param,
            "Best_Val": best_r["Value"],
            "Best_Val_AUPRC": best_r["Val_AUPRC"],
            "Delta_AUPRC": delta_auprc,
            "Delta_ECE": delta_ece,
            "Khuyen_Nghi": verdict,
        })

    return detail_rows, verdict_rows


if __name__ == "__main__":
    t0 = time.time()
    random_state = 1995

    dataset = load_data_main(pooling_methods="attention", time_unit="days", embeddings_root="../data_temp")
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)

    tr_m, va_m, te_m = get_patient_wise_single_split(
        dataset["patient_ID"], dataset["labels"], test_size=0.20, val_size=0.15, random_state=random_state
    )
    full_splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
    val_only_splits = {
        "train": full_splits["train"],
        "val": full_splits["val"],
        "test": full_splits["val"],
    }
    scaler_dim = full_splits["train"]["sc"].shape[1]

    all_details, all_verdicts = [], []

    d1, v1 = run_sweep(
        model_tag="1. Standard LTR (GOC)",
        build_fn=lambda: OriginalStandardLTR(emb, scaler_dim=scaler_dim),
        is_improved=False,
        base_cfg={"lr": 5e-3, "regu_orig": 0.01},
        sweep_plan={
            "lr": [1e-3, 3e-3, 5e-3, 1e-2],
            "regu_orig": [0.0, 1e-3, 1e-2, 1e-1],
        },
        val_only_splits=val_only_splits,
        seed=random_state,
    )
    all_details.extend(d1)
    all_verdicts.extend(v1)

    d2, v2 = run_sweep(
        model_tag="3. Standard LTR (CAI TIEN)",
        build_fn=lambda: ImprovedStandardLTR(emb, scaler_dim=scaler_dim),
        is_improved=True,
        base_cfg={"lr": 3e-3, "tau": 1.0, "focal_gamma": 2.0},
        sweep_plan={
            "lr": [1e-3, 3e-3, 5e-3, 1e-2],
            "tau": [0.0, 0.5, 1.0, 1.5],
            "focal_gamma": [0.0, 1.0, 2.0],
        },
        val_only_splits=val_only_splits,
        seed=random_state,
    )
    all_details.extend(d2)
    all_verdicts.extend(v2)

    df_detail = pd.DataFrame(all_details)
    df_verdict = pd.DataFrame(all_verdicts)

    print("\n" + "=" * 115)
    print("BANG TONG HOP DO NHAY SIEU THAM SO: STANDARD LTR (GOC & CAI TIEN)")
    print("=" * 115)
    print(df_verdict.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_survey")
    os.makedirs(out_dir, exist_ok=True)
    df_detail.to_csv(os.path.join(out_dir, "standard_sensitivity_detail.csv"), index=False)
    df_verdict.to_csv(os.path.join(out_dir, "standard_sensitivity_verdict.csv"), index=False)
    print(f"\n>>> Hoan tat sau {time.time() - t0:.1f}s. Luu tai: {out_dir}")
