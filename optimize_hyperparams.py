"""
optimize_hyperparams.py
Tối ưu hóa siêu tham số bằng Optuna (TPE) cho AdaptivePersonalizedLTR
và thực hiện thí nghiệm đối chứng: Chưa tối ưu (Default) vs. Khảo sát độ nhạy vs. Optuna.

Đặt file tại thư mục gốc: Generalized_Logistic_Tensor_Regression_MIMIC/
Chạy lệnh:
    pip install optuna
    python optimize_hyperparams.py
"""

import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

try:
    import optuna
    from optuna.importance import get_param_importances
except ImportError:
    print("[Loi] Chua cai thu vien optuna. Hay chay lenh: pip install optuna")
    sys.exit(1)

# ==================== CẤU HÌNH THÍ NGHIỆM ====================
N_TRIALS = 30                 # Số lượt tìm kiếm Optuna (MacBook Air: ~30 trials mất ~5-7 phút)
OPTUNA_MAX_EPOCHS = 25        # Số epoch tối đa trong mỗi trial tìm kiếm
OPTUNA_PATIENCE = 6
FINAL_MAX_EPOCHS = 35         # Số epoch cho bước so sánh chốt trên tập Test
FINAL_PATIENCE = 8
SPLIT_SEED = 1995             # Giữ cố định cách chia bệnh nhân Train/Val/Test để so sánh công bằng
EVAL_SEEDS = [1995, 2024, 42] # Chạy 3 seed khởi tạo ở bước chốt để có Mean ± Std thuyết phục
ECE_LIMIT = 0.02              # Ngưỡng ràng buộc hiệu chuẩn CDSS trong hàm mục tiêu Optuna

# 2 cấu hình đối chứng cố định
DEFAULT_PARAMS = {
    "lr": 0.003,
    "focal_gamma": 2.0,
    "tau": 0.5,
    "rank_r": 4,
    "hyper_hidden": 16,
    "regu_delta": 1e-4,
}

SENSITIVITY_PARAMS = {
    "lr": 0.02,
    "focal_gamma": 0.0,
    "tau": 0.5,
    "rank_r": 4,
    "hyper_hidden": 16,
    "regu_delta": 1e-4,
}

# ==================== NẠP MODULE AN TOÀN (KHÔNG LẪN TRAINER) ====================
PROJECT_ROOT = Path(__file__).resolve().parent
STD_DIR = PROJECT_ROOT / "Standard_Logistic_Tensor_Regression"
PERS_DIR = PROJECT_ROOT / "Personalized_Logistic_Tensor_Regression"
OUT_DIR = PROJECT_ROOT / "results_optuna"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(PERS_DIR) not in sys.path:
    sys.path.insert(0, str(PERS_DIR))
if str(STD_DIR) not in sys.path:
    sys.path.append(str(STD_DIR))

from load_data import load_data_main
from utils import (
    compute_causal_history,
    get_patient_wise_single_split,
    prepare_fold_splits,
    train_ltr_model,
)

# Import đích danh trainer.py bên Personalized để tránh xung đột với Standard
_spec = importlib.util.spec_from_file_location("pers_trainer_opt", PERS_DIR / "trainer.py")
_pers_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pers_trainer)
AdaptivePersonalizedLTR = _pers_trainer.AdaptivePersonalizedLTR


def run_single_config(emb, scaler_dim, splits_dict, params, max_epochs, patience, seed):
    """Huấn luyện 1 cấu hình siêu tham số và trả về dict chỉ số đánh giá."""
    model = AdaptivePersonalizedLTR(
        emb,
        scaler_dim=scaler_dim,
        rank_r=int(params["rank_r"]),
        hyper_hidden=int(params["hyper_hidden"]),
    )
    _, metrics, *_ = train_ltr_model(
        model,
        splits_dict,
        is_improved=True,
        lr=float(params["lr"]),
        tau=float(params["tau"]),
        focal_gamma=float(params["focal_gamma"]),
        regu_delta=float(params["regu_delta"]),
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
    )
    return {
        "AUROC": float(metrics.get("AUROC", np.nan)),
        "AUPRC": float(metrics.get("AUPRC", np.nan)),
        "F1": float(metrics.get("F1", np.nan)),
        "ECE": float(metrics.get("ECE", np.nan)),
        "Mean_Gamma": float(metrics.get("Mean_Gamma", np.nan)),
    }


def evaluate_config_multiseed(name, emb, scaler_dim, splits, params, seeds):
    """Đánh giá 1 cấu hình trên cả tập Val và tập Test (độc lập) qua nhiều seed khởi tạo."""
    val_splits = {"train": splits["train"], "val": splits["val"], "test": splits["val"]}
    val_runs, test_runs = [], []

    print(f"\n>>> Dang danh gia [{name}] qua {len(seeds)} seeds: {params}")
    for sd in seeds:
        # Đánh giá trên Test (tập Test chưa từng được Optuna nhìn thấy)
        m_test = run_single_config(
            emb, scaler_dim, splits, params, FINAL_MAX_EPOCHS, FINAL_PATIENCE, seed=sd
        )
        # Đánh giá tương ứng trên Val để đối chiếu mức độ khớp Val vs Test
        m_val = run_single_config(
            emb, scaler_dim, val_splits, params, FINAL_MAX_EPOCHS, FINAL_PATIENCE, seed=sd
        )
        test_runs.append(m_test)
        val_runs.append(m_val)
        print(
            f"    Seed {sd:4d} | Test AUROC: {m_test['AUROC']:.4f} | Test AUPRC: {m_test['AUPRC']:.4f} "
            f"| Test F1: {m_test['F1']:.4f} | Test ECE: {m_test['ECE']:.4f} | Gamma: {m_test['Mean_Gamma']:.3f}"
        )

    summary = {"Config": name}
    for prefix, runs in [("Val", val_runs), ("Test", test_runs)]:
        df_r = pd.DataFrame(runs)
        for col in ["AUROC", "AUPRC", "F1", "ECE", "Mean_Gamma"]:
            summary[f"{prefix}_{col}_Mean"] = float(df_r[col].mean())
            summary[f"{prefix}_{col}_Std"] = float(df_r[col].std(ddof=0))
    summary["Params_JSON"] = json.dumps(params)
    return summary, test_runs


def plot_optuna_history(trials_df, save_path):
    """Biểu đồ 1: Quá trình hội tụ của Optuna qua các Trial."""
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    valid_df = trials_df.dropna(subset=["val_auprc"])
    x = valid_df["trial"].to_numpy()
    y = valid_df["val_auprc"].to_numpy()
    best_so_far = np.maximum.accumulate(y)

    ax.scatter(x, y, color="#3182CE", alpha=0.65, s=38, label="Val AUPRC từng Trial")
    ax.plot(x, best_so_far, color="#E53E3E", lw=2.2, label="Giá trị tốt nhất tích lũy")
    ax.set_xlabel("Số thứ tự Trial (Optuna TPE)")
    ax.set_ylabel("Validation AUPRC")
    ax.set_title("Quá trình Tối ưu hóa Siêu tham số bằng Optuna (Adaptive PLTR)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_param_importance(study, save_path):
    """Biểu đồ 2: Độ quan trọng của từng siêu tham số (fANOVA)."""
    try:
        imp = get_param_importances(study)
    except Exception as exc:
        print(f"[Info] Bo qua bieu do Param Importance: {exc}")
        return

    names = list(imp.keys())[::-1]
    vals = [imp[k] for k in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(names, vals, color="#2B6CB0")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=9.5)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_xlabel("Tỷ trọng ảnh hưởng lên mục tiêu tối ưu (fANOVA Importance)")
    ax.set_title("Mức độ nhạy cảm của các Siêu tham số (Optuna fANOVA)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_before_after_comparison(comp_df, save_path):
    """Biểu đồ 3: So sánh trực quan Chưa tối ưu vs. Khảo sát độ nhạy vs. Optuna trên tập Test."""
    configs = comp_df["Config"].tolist()
    colors = ["#A0AEC0", "#3182CE", "#DD6B20"]

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.3))
    specs = [
        ("Test_AUROC", "Test AUROC (↑ cao hơn tốt hơn)"),
        ("Test_AUPRC", "Test AUPRC (↑ cao hơn tốt hơn)"),
        ("Test_F1", "Test F1-Score (↑ cao hơn tốt hơn)"),
        ("Test_ECE", "Test ECE (↓ thấp hơn tốt hơn)"),
    ]

    for ax, (metric_key, title) in zip(axes, specs):
        means = comp_df[f"{metric_key}_Mean"].to_numpy()
        stds = comp_df[f"{metric_key}_Std"].to_numpy()
        x = np.arange(len(configs))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors[: len(configs)], width=0.58)
        ax.set_xticks(x)
        ax.set_xticklabels(configs, fontsize=8.8, rotation=12)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        top_y = max(means + stds) * 1.18 if max(means + stds) > 0 else 0.1
        ax.set_ylim(0, top_y)
        for bar, m in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + top_y * 0.03,
                f"{m:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    plt.suptitle(
        "So sánh Hiệu năng Adaptive PLTR trên Tập Test: Chưa tối ưu vs. Đã tối ưu hóa Siêu tham số",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t_start = time.perf_counter()
    os.chdir(PERS_DIR)

    print("=== 1. NAP DU LIEU MIMIC-IV & CHIA TAP PATIENT-WISE ===")
    dataset = load_data_main(
        pooling_methods="attention",
        time_unit="days",
        embeddings_root=str(PROJECT_ROOT / "data_temp"),
    )
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)

    tr_m, va_m, te_m = get_patient_wise_single_split(
        dataset["patient_ID"], dataset["labels"], test_size=0.20, val_size=0.15, random_state=SPLIT_SEED
    )
    splits = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
    scaler_dim = int(splits["train"]["sc"].shape[1])

    # Tập chỉ gồm Train & Val cho Optuna (TUYỆT ĐỐI KHÔNG CHẠM TEST)
    optuna_splits = {"train": splits["train"], "val": splits["val"], "test": splits["val"]}

    print(f"\n=== 2. CHAY OPTUNA TPE ({N_TRIALS} TRIALS TREN TAP VALIDATION) ===")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_logs = []

    def objective(trial):
        params = {
            "lr": trial.suggest_float("lr", 1e-3, 3e-2, log=True),
            "focal_gamma": trial.suggest_categorical("focal_gamma", [0.0, 0.5, 1.0, 1.5, 2.0]),
            "tau": trial.suggest_float("tau", 0.25, 1.5),
            "rank_r": trial.suggest_categorical("rank_r", [2, 4, 8, 16]),
            "hyper_hidden": trial.suggest_categorical("hyper_hidden", [8, 16, 32, 64]),
            "regu_delta": trial.suggest_float("regu_delta", 1e-5, 1e-2, log=True),
        }
        try:
            m_val = run_single_config(
                emb, scaler_dim, optuna_splits, params, OPTUNA_MAX_EPOCHS, OPTUNA_PATIENCE, seed=SPLIT_SEED
            )
        except Exception:
            m_val = {"AUROC": np.nan, "AUPRC": np.nan, "F1": np.nan, "ECE": np.nan, "Mean_Gamma": np.nan}

        if not (np.isfinite(m_val["AUPRC"]) and np.isfinite(m_val["ECE"])):
            trial_logs.append({
                "trial": trial.number,
                **params,
                "val_auroc": np.nan,
                "val_auprc": np.nan,
                "val_f1": np.nan,
                "val_ece": np.nan,
                "val_gamma": np.nan,
                "objective_score": -0.1,
            })
            print(
                f"[Trial {trial.number:02d}/{N_TRIALS-1:02d}] DIVERGED (NaN) -> bo qua | "
                f"lr={params['lr']:.4f}, fg={params['focal_gamma']}, "
                f"r={params['rank_r']}, h={params['hyper_hidden']}"
            )
            return -0.1

        # Mục tiêu tối ưu: Val AUPRC kèm phạt nếu ECE vượt ngưỡng 0.02
        ece_penalty = 0.15 * max(0.0, m_val["ECE"] - ECE_LIMIT)
        score = m_val["AUPRC"] - ece_penalty

        log_row = {
            "trial": trial.number,
            **params,
            "val_auroc": m_val["AUROC"],
            "val_auprc": m_val["AUPRC"],
            "val_f1": m_val["F1"],
            "val_ece": m_val["ECE"],
            "val_gamma": m_val["Mean_Gamma"],
            "objective_score": score,
        }
        trial_logs.append(log_row)
        print(
            f"[Trial {trial.number:02d}/{N_TRIALS-1:02d}] Score={score:.4f} | "
            f"Val AUPRC={m_val['AUPRC']:.4f} | Val AUROC={m_val['AUROC']:.4f} | "
            f"Val ECE={m_val['ECE']:.4f} | lr={params['lr']:.4f}, fg={params['focal_gamma']}, "
            f"r={params['rank_r']}, h={params['hyper_hidden']}, tau={params['tau']:.2f}"
        )
        return score

    sampler = optuna.samplers.TPESampler(seed=SPLIT_SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    # Nạp trước 2 điểm khởi đầu (Default và Sensitivity) để Optuna học phân phối nhanh hơn
    study.enqueue_trial(DEFAULT_PARAMS)
    study.enqueue_trial(SENSITIVITY_PARAMS)
    study.optimize(objective, n_trials=N_TRIALS)

    best_params = dict(study.best_params)
    trials_df = pd.DataFrame(trial_logs)
    trials_df.to_csv(OUT_DIR / "optuna_trials_history.csv", index=False)

    with open(OUT_DIR / "best_hyperparams.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print("\n=== BO THAM SO TOT NHAT OPTUNA TIM DUOC (TREN VALIDATION) ===")
    for k, v in best_params.items():
        print(f"  {k:14s}: {v}")

    print("\n=== 3. SO SANH A/B CONG BANG TREN TAP TEST DOC LAP (CHUA TUNG CHAM TOI) ===")
    comp_rows = []
    for label, cfg in [
        ("1. Default\n(Chưa tối ưu)", DEFAULT_PARAMS),
        ("2. Sensitivity\n(Thủ công)", SENSITIVITY_PARAMS),
        ("3. Optuna TPE\n(Tối ưu tự động)", best_params),
    ]:
        row, _ = evaluate_config_multiseed(label.replace("\n", " "), emb, scaler_dim, splits, cfg, EVAL_SEEDS)
        row["Short_Label"] = label
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)

    # Tính % cải thiện của Optuna so với bản Default (Chưa tối ưu)
    def_row = comp_df.iloc[0]
    opt_row = comp_df.iloc[2]
    print("\n================ BANG TONG KET: CHUA TOI UU vs. DA TOI UU (TEST SET) ================")
    for metric, better in [("Test_AUROC", "up"), ("Test_AUPRC", "up"), ("Test_F1", "up"), ("Test_ECE", "down")]:
        d_m, d_s = def_row[f"{metric}_Mean"], def_row[f"{metric}_Std"]
        o_m, o_s = opt_row[f"{metric}_Mean"], opt_row[f"{metric}_Std"]
        rel_pct = ((o_m - d_m) / max(abs(d_m), 1e-8)) * 100.0
        sign = "+" if rel_pct >= 0 else ""
        print(
            f"  {metric:12s} | Default: {d_m:.4f} ± {d_s:.4f}  -->  Optuna: {o_m:.4f} ± {o_s:.4f} "
            f"({sign}{rel_pct:.1f}%)"
        )
    print("=====================================================================================")

    comp_df_save = comp_df.drop(columns=["Short_Label"])
    comp_df_save.to_csv(OUT_DIR / "comparison_before_after_optuna.csv", index=False)

    # Vẽ 3 biểu đồ 300 DPI cho báo cáo & slide
    plot_optuna_history(trials_df, OUT_DIR / "fig1_optuna_history.png")
    plot_param_importance(study, OUT_DIR / "fig2_param_importance.png")

    plot_df = comp_df.copy()
    plot_df["Config"] = plot_df["Short_Label"]
    plot_before_after_comparison(plot_df, OUT_DIR / "fig3_before_after_comparison.png")

    elapsed = (time.perf_counter() - t_start) / 60.0
    print(f"\n>>> Hoan tat sau {elapsed:.1f} phut! Da luu bang & 3 bieu do tai: {OUT_DIR}")