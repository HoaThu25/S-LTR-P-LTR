"""
run_final_5fold_cv.py
Chốt bảng 5-Fold Patient-Wise Cross-Validation theo thiết kế 2x2:
  - Nhánh kiến trúc: Improved S-LTR vs. Adaptive P-LTR
  - Siêu tham số:    Default (Chưa tối ưu) vs. Optuna-TPE (Đã tối ưu)
Kèm phân tầng theo số lượt tái khám (N_prev = 0, >=1, >=2) & Paired t-test.

Chạy lệnh tại thư mục gốc:
    python run_final_5fold_cv.py
"""

import importlib.util
import inspect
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
from scipy.stats import ttest_rel
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore")

# ==================== CẤU HÌNH CHỐT 5-FOLD CV ====================
N_FOLDS = 5
VAL_RATIO = 0.15
MAX_EPOCHS = 35
PATIENCE = 8
BASE_SEED = 1995

DEFAULT_PARAMS = {
    "lr": 0.003,
    "focal_gamma": 2.0,
    "tau": 0.5,
    "rank_r": 4,
    "hyper_hidden": 16,
    "regu_delta": 1e-4,
}

FALLBACK_OPTUNA_PARAMS = {
    "lr": 0.028079695400379717,
    "focal_gamma": 0.0,
    "tau": 0.8885819192035749,
    "rank_r": 4,
    "hyper_hidden": 16,
    "regu_delta": 0.005811908961308926,
}

PROJECT_ROOT = Path(__file__).resolve().parent
STD_DIR = PROJECT_ROOT / "Standard_Logistic_Tensor_Regression"
PERS_DIR = PROJECT_ROOT / "Personalized_Logistic_Tensor_Regression"
OUT_DIR = PROJECT_ROOT / "results_5fold_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(PERS_DIR) not in sys.path:
    sys.path.insert(0, str(PERS_DIR))
if str(STD_DIR) not in sys.path:
    sys.path.append(str(STD_DIR))

from load_data import load_data_main
from utils import compute_causal_history, prepare_fold_splits, train_ltr_model


def _load_module(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pick_main_ltr_class(trainer_path, mod_name):
    """Chọn đúng class mô hình chính (ưu tiên Improved/Adaptive) trong trainer.py."""
    mod = _load_module(mod_name, trainer_path)
    candidates = []
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if not issubclass(obj, torch.nn.Module) or obj is torch.nn.Module:
            continue
        if obj.__module__ != mod_name:
            continue
        nl = obj.__name__.lower()
        params = [p.lower() for p in list(inspect.signature(obj.__init__).parameters.keys())[1:]]
        if "ltr" in nl or nl == "net" or any("scaler" in p for p in params):
            candidates.append(obj)

    if not candidates:
        raise RuntimeError(f"Khong tim thay class mo hinh LTR nao trong {trainer_path}")

    for cls in candidates:
        nl = cls.__name__.lower()
        if "adapt" in nl or "improv" in nl:
            return cls
    return candidates[-1]


def _instantiate_model(cls, emb, scaler_dim, params):
    """Khởi tạo linh hoạt cả Improved S-LTR lẫn Adaptive P-LTR theo chữ ký __init__."""
    sig = inspect.signature(cls.__init__)
    p_list = [p for name, p in sig.parameters.items() if name != "self"]
    kwargs = {}
    for idx, p in enumerate(p_list):
        pname = p.name.lower()
        if idx == 0 and ("emb" in pname or "weight" in pname or p.default is inspect.Parameter.empty):
            kwargs[p.name] = emb
        elif "scaler" in pname or "lab" in pname or "clinical" in pname:
            kwargs[p.name] = scaler_dim
        elif pname in ("rank_r", "rank", "r"):
            kwargs[p.name] = int(params["rank_r"])
        elif pname in ("hyper_hidden", "hidden_dim", "hyper_dim"):
            kwargs[p.name] = int(params["hyper_hidden"])
    return cls(**kwargs)


@torch.no_grad()
def _predict_split_probs(model, sp_dict, batch_size=512):
    """Dự đoán xác suất an toàn cho S-LTR / P-LTR, tự bỏ qua cờ tùy chọn như return_xai."""
    model.eval()
    device = next(model.parameters()).device
    sig = inspect.signature(model.forward)
    params = [(k, v) for k, v in sig.parameters.items() if k != "self"]

    X = sp_dict["X"]
    sc = sp_dict["sc"]
    tm_raw = sp_dict["tm_raw"]
    tm_sc = sp_dict["tm_sc"]
    nv = sp_dict["nv"]
    ch = sp_dict["ch"]
    n = len(X)
    probs_all = []

    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        bx = torch.as_tensor(X[i:j], dtype=torch.long, device=device)
        bsc = torch.as_tensor(sc[i:j], dtype=torch.float32, device=device)
        bt_raw = torch.as_tensor(tm_raw[i:j], dtype=torch.float32, device=device)
        bt_sc = torch.as_tensor(tm_sc[i:j], dtype=torch.float32, device=device)
        bnv = torch.as_tensor(nv[i:j], dtype=torch.float32, device=device)
        bch = torch.as_tensor(ch[i:j], dtype=torch.float32, device=device)

        kwargs = {}
        for idx, (name, param) in enumerate(params):
            nl = name.lower()
            if isinstance(param.default, bool) or "return" in nl:
                continue
            if idx == 0:
                kwargs[name] = bx
            elif "nv" in nl or "visit" in nl or "prev" in nl:
                kwargs[name] = bnv
            elif "ch" in nl or "hist" in nl:
                kwargs[name] = bch
            elif ("tm" in nl or "time" in nl or nl.startswith("t")) and ("sc" in nl or "norm" in nl):
                kwargs[name] = bt_sc
            elif "tm" in nl or "time" in nl or nl.startswith("t_") or nl in ("t", "dt", "te", "elapse"):
                kwargs[name] = bt_raw
            elif idx == 1 or "sc" in nl or "lab" in nl or "clin" in nl or "scaler" in nl:
                kwargs[name] = bsc
            elif param.default is inspect.Parameter.empty:
                kwargs[name] = bt_raw

        out = model(**kwargs)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        if logits.ndim == 2 and logits.shape[1] == 2:
            pr = torch.softmax(logits, dim=1)[:, 1]
        else:
            pr = torch.sigmoid(logits.reshape(-1))
        probs_all.append(pr.detach().cpu().numpy())

    return np.concatenate(probs_all, axis=0)


def _eval_subgroup_metrics(y_true, probs, nv_arr):
    groups = {
        "All_Visits": np.ones(len(y_true), dtype=bool),
        "ColdStart_N0": nv_arr == 0,
        "Repeat_Nge1": nv_arr >= 1,
        "Frequent_Nge2": nv_arr >= 2,
    }
    res = {}
    for gname, mask in groups.items():
        yg, pg = y_true[mask], probs[mask]
        if len(yg) > 0 and len(np.unique(yg)) == 2 and np.all(np.isfinite(pg)):
            res[f"{gname}_AUROC"] = float(roc_auc_score(yg, pg))
            res[f"{gname}_AUPRC"] = float(average_precision_score(yg, pg))
        else:
            res[f"{gname}_AUROC"] = np.nan
            res[f"{gname}_AUPRC"] = np.nan
    return res


def generate_patient_wise_5folds(patient_ids, labels, n_folds=5, val_ratio=0.15, seed=1995):
    """Tạo 5 fold phân tầng cấp độ bệnh nhân (0% rò rỉ bệnh nhân giữa Train/Val/Test)."""
    pids = np.asarray(patient_ids)
    y = np.asarray(labels)
    df_p = pd.DataFrame({"pid": pids, "y": y}).groupby("pid", sort=True)["y"].max()
    unique_pats = df_p.index.to_numpy()
    pat_labels = df_p.to_numpy()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []

    for fold_idx, (trva_idx, te_idx) in enumerate(skf.split(unique_pats, pat_labels)):
        trva_pats = unique_pats[trva_idx]
        trva_y = pat_labels[trva_idx]
        te_pats = unique_pats[te_idx]

        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed + fold_idx)
        tr_sub, va_sub = next(sss.split(trva_pats, trva_y))
        tr_pats, va_pats = trva_pats[tr_sub], trva_pats[va_sub]

        assert len(set(tr_pats) & set(te_pats)) == 0
        assert len(set(va_pats) & set(te_pats)) == 0
        assert len(set(tr_pats) & set(va_pats)) == 0

        folds.append((np.isin(pids, tr_pats), np.isin(pids, va_pats), np.isin(pids, te_pats)))
    return folds


def _fmt_mean_std(arr):
    arr = np.asarray(arr, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return "-"
    return f"{np.mean(valid):.4f} ± {np.std(valid, ddof=1 if len(valid) > 1 else 0):.4f}"


def plot_cv5_benchmark(summary_df, save_path):
    """Biểu đồ 1: So sánh 4 cấu hình (2x2: S-LTR vs. P-LTR × Default vs. Optuna) trên 5-Fold CV."""
    models = summary_df["Short_Name"].tolist()
    colors = ["#CBD5E0", "#3182CE", "#F6AD55", "#DD6B20"]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.5))
    specs = [
        ("AUROC", "5-Fold AUROC (↑)"),
        ("AUPRC", "5-Fold AUPRC (↑)"),
        ("F1", "5-Fold F1-Score (↑)"),
        ("ECE", "5-Fold ECE (↓)"),
    ]

    for ax, (metric, title) in zip(axes, specs):
        means = summary_df[f"{metric}_Mean"].to_numpy()
        stds = summary_df[f"{metric}_Std"].to_numpy()
        x = np.arange(len(models))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors[: len(models)], width=0.58, edgecolor="#2D3748", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        top_y = float(np.nanmax(means + stds)) * 1.22 if np.any(np.isfinite(means)) else 0.1
        ax.set_ylim(0, max(top_y, 0.02))
        for bar, m, s in zip(bars, means, stds):
            if np.isfinite(m):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    m + s + top_y * 0.02,
                    f"{m:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )

    plt.suptitle(
        "So sánh 5-Fold Patient-Wise CV: Improved S-LTR vs. Adaptive P-LTR (Default vs. Optuna-TPE)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cv5_fold_stability(detail_df, model_order, short_map, save_path):
    """Biểu đồ 2: Boxplot phân bố AUPRC và ECE qua 5 Folds."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    labels = [short_map[m] for m in model_order]
    colors = ["#CBD5E0", "#3182CE", "#F6AD55", "#DD6B20"]

    for ax, metric, title in [
        (axes[0], "AUPRC", "Độ ổn định AUPRC qua 5 Folds (↑)"),
        (axes[1], "ECE", "Độ ổn định Calibration ECE qua 5 Folds (↓)"),
    ]:
        data = [detail_df.loc[detail_df["Model"] == m, metric].dropna().to_numpy() for m in model_order]
        bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.48)
        for patch, c in zip(bp["boxes"], colors[: len(data)]):
            patch.set_facecolor(c)
            patch.set_alpha(0.8)
        for i, vals in enumerate(data, start=1):
            ax.scatter(np.full_like(vals, i, dtype=float), vals, color="#1A202C", s=26, zorder=3)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="x", labelsize=8.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_sltr_vs_pltr_by_visits(sub_df, save_path):
    """Biểu đồ 3: Đường đối chứng S-LTR vs. P-LTR theo độ dài lịch sử tái khám (N_prev)."""
    stages = ["ColdStart_N0", "Repeat_Nge1", "Frequent_Nge2"]
    x_labels = ["Khám lần đầu\n(N_prev = 0)", "Tái khám\n(N_prev ≥ 1)", "Tái khám nhiều\n(N_prev ≥ 2)"]
    x = np.arange(len(stages))
    styles = [
        ("#718096", "--", "s", 1.7),
        ("#2B6CB0", "--", "o", 2.3),
        ("#ED8936", "-", "^", 1.8),
        ("#C53030", "-", "*", 2.7),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, metric, title in [
        (axes[0], "AUPRC", "AUPRC theo lịch sử tái khám (S-LTR vs. P-LTR)"),
        (axes[1], "AUROC", "AUROC theo lịch sử tái khám (S-LTR vs. P-LTR)"),
    ]:
        for idx, (_, row) in enumerate(sub_df.iterrows()):
            c, ls, mk, lw = styles[idx % len(styles)]
            means = [row[f"{st}_{metric}_Mean"] for st in stages]
            stds = [row[f"{st}_{metric}_Std"] for st in stages]
            ax.errorbar(x, means, yerr=stds, color=c, linestyle=ls, marker=mk, lw=lw, capsize=3.5, label=row["Model"])
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9.5)
        ax.set_ylabel(metric)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.3)

    plt.suptitle(
        "Đối chứng S-LTR (nét đứt) vs. Adaptive P-LTR (nét liền) theo Số lượt Tái khám",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_latex_table(summary_df, save_path):
    """Xuất bảng LaTeX booktabs sẵn sàng dán vào báo cáo / Overleaf."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Kết quả 5-Fold Patient-Wise Cross-Validation (Mean $\pm$ Std): Improved S-LTR vs. Adaptive P-LTR}",
        r"\label{tab:cv5_2x2_benchmark}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Mô hình} & \textbf{AUROC ($\uparrow$)} & \textbf{AUPRC ($\uparrow$)} & \textbf{F1 ($\uparrow$)} & \textbf{ECE ($\downarrow$)} & \textbf{Mean $\gamma$} \\",
        r"\midrule",
    ]
    for _, row in summary_df.iterrows():
        mname = row["Model"].replace("_", r"\_")
        is_best = ("P-LTR" in row["Model"]) and ("Optuna" in row["Model"])
        fmt = (lambda s: rf"\textbf{{{s}}}") if is_best else (lambda s: s)
        lines.append(
            f"{fmt(mname)} & {fmt(row['AUROC_Fmt'])} & {fmt(row['AUPRC_Fmt'])} & "
            f"{fmt(row['F1_Fmt'])} & {fmt(row['ECE_Fmt'])} & {fmt(row['Gamma_Fmt'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    Path(save_path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    t0 = time.perf_counter()
    os.chdir(PERS_DIR)

    # 1. Nạp bộ siêu tham số Optuna tốt nhất
    optuna_json = PROJECT_ROOT / "results_optuna" / "best_hyperparams.json"
    if optuna_json.exists():
        optuna_params = json.loads(optuna_json.read_text(encoding="utf-8"))
        print(f">>> Da nap bo tham so Optuna tu {optuna_json}:")
    else:
        optuna_params = dict(FALLBACK_OPTUNA_PARAMS)
        print(">>> Dung bo tham so Optuna du phong:")
    print("   ", optuna_params)

    # 2. Tự động nhận diện đúng 2 class sau cải tiến ở Standard & Personalized
    std_cls = _pick_main_ltr_class(STD_DIR / "trainer.py", "std_trainer_cv5")
    pers_cls = _pick_main_ltr_class(PERS_DIR / "trainer.py", "pers_trainer_cv5")
    print(f"\n>>> Class phat hien: Standard = {std_cls.__name__} | Personalized = {pers_cls.__name__}")

    model_specs = [
        {"name": "1. Improved S-LTR (Default)",    "short": "S-LTR\n(Default)",  "cls": std_cls,  "params": dict(DEFAULT_PARAMS)},
        {"name": "2. Improved S-LTR (Optuna-TPE)", "short": "S-LTR\n(Optuna)",   "cls": std_cls,  "params": dict(optuna_params)},
        {"name": "3. Adaptive P-LTR (Default)",    "short": "P-LTR\n(Default)",  "cls": pers_cls, "params": dict(DEFAULT_PARAMS)},
        {"name": "4. Adaptive P-LTR (Optuna-TPE)", "short": "P-LTR\n(Optuna)",   "cls": pers_cls, "params": dict(optuna_params)},
    ]

    # 3. Nạp dữ liệu & chia cố định 5 Folds Patient-Wise
    print("\n=== 1. NAP DU LIEU MIMIC-IV & CHIA 5-FOLD PATIENT-WISE STRATIFIED ===")
    dataset = load_data_main(
        pooling_methods="attention",
        time_unit="days",
        embeddings_root=str(PROJECT_ROOT / "data_temp"),
    )
    emb = dataset["embeddings"]
    nv, ch = compute_causal_history(dataset["main_features"], dataset["patient_ID"], emb)

    fold_masks = generate_patient_wise_5folds(
        dataset["patient_ID"], dataset["labels"], n_folds=N_FOLDS, val_ratio=VAL_RATIO, seed=BASE_SEED
    )
    fold_splits = []
    for f_idx, (tr_m, va_m, te_m) in enumerate(fold_masks, start=1):
        sp = prepare_fold_splits(dataset, nv, ch, tr_m, va_m, te_m)
        fold_splits.append(sp)
        print(
            f"  Fold {f_idx}: Train={int(tr_m.sum())} (pos={int(dataset['labels'][tr_m].sum())}) | "
            f"Val={int(va_m.sum())} | Test={int(te_m.sum())} (pos={int(dataset['labels'][te_m].sum())})"
        )
    scaler_dim = int(fold_splits[0]["train"]["sc"].shape[1])

    # 4. Chạy 5-Fold CV cho ma trận 2x2 (4 cấu hình × 5 folds = 20 lượt)
    print("\n=== 2. CHAY 5-FOLD CROSS-VALIDATION (MA TRAN 2x2: S-LTR vs. P-LTR) ===")
    detail_rows = []

    for spec in model_specs:
        m_name, params = spec["name"], spec["params"]
        print(f"\n>>> Dang chay: {m_name}")
        for f_idx, sp in enumerate(fold_splits, start=1):
            model = _instantiate_model(spec["cls"], emb, scaler_dim, params)
            trained_m, metrics, *_ = train_ltr_model(
                model,
                sp,
                is_improved=True,
                lr=float(params["lr"]),
                tau=float(params["tau"]),
                focal_gamma=float(params["focal_gamma"]),
                regu_delta=float(params["regu_delta"]),
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                seed=BASE_SEED + f_idx,
            )
            eval_m = trained_m if isinstance(trained_m, torch.nn.Module) else model
            te_probs = _predict_split_probs(eval_m, sp["test"])

            row = {
                "Model": m_name,
                "Fold": f_idx,
                "AUROC": float(metrics.get("AUROC", np.nan)),
                "AUPRC": float(metrics.get("AUPRC", np.nan)),
                "F1": float(metrics.get("F1", np.nan)),
                "ECE": float(metrics.get("ECE", np.nan)),
                "Mean_Gamma": float(metrics.get("Mean_Gamma", np.nan)),
            }
            row.update(_eval_subgroup_metrics(sp["test"]["y"], te_probs, sp["test"]["nv"]))
            detail_rows.append(row)

            g_str = f"{row['Mean_Gamma']:.3f}" if np.isfinite(row["Mean_Gamma"]) else "  -  "
            print(
                f"    Fold {f_idx}/{N_FOLDS} | AUROC: {row['AUROC']:.4f} | AUPRC: {row['AUPRC']:.4f} "
                f"| F1: {row['F1']:.4f} | ECE: {row['ECE']:.4f} | Gamma: {g_str} "
                f"| N>=2 AUPRC: {row['Frequent_Nge2_AUPRC']:.4f}"
            )

    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(OUT_DIR / "cv5_per_fold_details.csv", index=False)

    # 5. Tổng hợp bảng Mean ± Std toàn bộ và theo phân nhóm N_prev
    model_order = [s["name"] for s in model_specs]
    short_map = {s["name"]: s["short"] for s in model_specs}

    summary_rows, sub_rows = [], []
    for m_name in model_order:
        sub = detail_df[detail_df["Model"] == m_name]
        s_row = {"Model": m_name, "Short_Name": short_map[m_name]}
        for met in ["AUROC", "AUPRC", "F1", "ECE", "Mean_Gamma"]:
            vals = sub[met].dropna().to_numpy()
            s_row[f"{met}_Mean"] = float(np.mean(vals)) if len(vals) else np.nan
            s_row[f"{met}_Std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        s_row["AUROC_Fmt"] = _fmt_mean_std(sub["AUROC"])
        s_row["AUPRC_Fmt"] = _fmt_mean_std(sub["AUPRC"])
        s_row["F1_Fmt"] = _fmt_mean_std(sub["F1"])
        s_row["ECE_Fmt"] = _fmt_mean_std(sub["ECE"])
        s_row["Gamma_Fmt"] = _fmt_mean_std(sub["Mean_Gamma"])
        summary_rows.append(s_row)

        r_sub = {"Model": m_name}
        for st in ["All_Visits", "ColdStart_N0", "Repeat_Nge1", "Frequent_Nge2"]:
            for met in ["AUROC", "AUPRC"]:
                col = f"{st}_{met}"
                vals = sub[col].dropna().to_numpy()
                r_sub[f"{col}_Mean"] = float(np.mean(vals)) if len(vals) else np.nan
                r_sub[f"{col}_Std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                r_sub[f"{col}_Fmt"] = _fmt_mean_std(vals)
        sub_rows.append(r_sub)

    summary_df = pd.DataFrame(summary_rows)
    sub_df = pd.DataFrame(sub_rows)
    summary_df.to_csv(OUT_DIR / "cv5_summary_table.csv", index=False)
    sub_df.to_csv(OUT_DIR / "cv5_sltr_vs_pltr_subgroups.csv", index=False)
    export_latex_table(summary_df, OUT_DIR / "cv5_latex_table.tex")

    # 6. Kiểm định thống kê Paired t-test cho 3 cặp so sánh cốt lõi
    pairs_to_test = [
        ("4. Adaptive P-LTR (Optuna-TPE)", "2. Improved S-LTR (Optuna-TPE)", "Hiệu quả Cá nhân hóa (P-LTR vs S-LTR)"),
        ("4. Adaptive P-LTR (Optuna-TPE)", "3. Adaptive P-LTR (Default)",    "Hiệu quả Optuna trên P-LTR"),
        ("2. Improved S-LTR (Optuna-TPE)", "1. Improved S-LTR (Default)",    "Hiệu quả Optuna trên S-LTR"),
    ]
    stat_rows = []
    for m_a, m_b, desc in pairs_to_test:
        sub_a = detail_df[detail_df["Model"] == m_a].sort_values("Fold")
        sub_b = detail_df[detail_df["Model"] == m_b].sort_values("Fold")
        st_row = {"Comparison": desc, "Model_A": m_a, "Model_B": m_b}
        for met in ["AUROC", "AUPRC", "F1", "ECE", "Frequent_Nge2_AUPRC"]:
            a, b = sub_a[met].to_numpy(), sub_b[met].to_numpy()
            mask = np.isfinite(a) & np.isfinite(b)
            if mask.sum() >= 2 and np.std(a[mask] - b[mask]) > 1e-12:
                _, p_val = ttest_rel(a[mask], b[mask])
                st_row[f"{met}_Diff"] = float(np.mean(a[mask] - b[mask]))
                st_row[f"{met}_pValue"] = float(p_val)
            else:
                st_row[f"{met}_Diff"] = np.nan
                st_row[f"{met}_pValue"] = np.nan
        stat_rows.append(st_row)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(OUT_DIR / "cv5_statistical_tests.csv", index=False)

    # 7. In báo cáo tóm tắt ra Terminal
    print("\n" + "=" * 96)
    print("BẢNG CHỐT 5-FOLD PATIENT-WISE CV (MA TRẬN 2x2: S-LTR vs. P-LTR × DEFAULT vs. OPTUNA)")
    print("=" * 96)
    print(f"{'Mô hình':34s} | {'AUROC':15s} | {'AUPRC':15s} | {'F1':15s} | {'ECE':15s}")
    print("-" * 96)
    for _, r in summary_df.iterrows():
        print(
            f"{r['Model']:34s} | {r['AUROC_Fmt']:15s} | {r['AUPRC_Fmt']:15s} "
            f"| {r['F1_Fmt']:15s} | {r['ECE_Fmt']:15s}"
        )
    print("=" * 96)

    print("\nĐỐI CHỨNG S-LTR vs. P-LTR THEO LỊCH SỬ TÁI KHÁM (5-FOLD AUPRC):")
    print(f"{'Mô hình':34s} | {'N_prev = 0':15s} | {'N_prev >= 1':15s} | {'N_prev >= 2':15s}")
    print("-" * 90)
    for _, r in sub_df.iterrows():
        print(
            f"{r['Model']:34s} | {r['ColdStart_N0_AUPRC_Fmt']:15s} "
            f"| {r['Repeat_Nge1_AUPRC_Fmt']:15s} | {r['Frequent_Nge2_AUPRC_Fmt']:15s}"
        )

    print("\nKIỂM ĐỊNH THỐNG KÊ PAIRED T-TEST (5 FOLDS):")
    for _, r in stat_df.iterrows():
        print(
            f"  [{r['Comparison']}] "
            f"ΔAUPRC={r['AUPRC_Diff']:+.4f} (p={r['AUPRC_pValue']:.4f}) | "
            f"ΔAUPRC(N>=2)={r['Frequent_Nge2_AUPRC_Diff']:+.4f} (p={r['Frequent_Nge2_AUPRC_pValue']:.4f}) | "
            f"ΔECE={r['ECE_Diff']:+.4f} (p={r['ECE_pValue']:.4f})"
        )

    # 8. Xuất 3 biểu đồ 300 DPI
    plot_cv5_benchmark(summary_df, OUT_DIR / "fig_cv5_benchmark.png")
    plot_cv5_fold_stability(detail_df, model_order, short_map, OUT_DIR / "fig_cv5_fold_stability.png")
    plot_sltr_vs_pltr_by_visits(sub_df, OUT_DIR / "fig_sltr_vs_pltr_by_visits.png")

    elapsed = (time.perf_counter() - t0) / 60.0
    print(f"\n>>> Hoan tat sau {elapsed:.1f} phut! Da luu bang, LaTeX & 3 bieu do tai: {OUT_DIR}")