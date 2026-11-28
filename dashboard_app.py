"""
dashboard.py
Interactive XAI-CDSS Dashboard for Heart Failure Advanced Therapy (HT/VAD vs. Medical Therapy)
Powered by Adaptive Personalized LTR + Dual-Stream Intrinsic XAI.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
STD_DIR = PROJECT_ROOT / "Standard_Logistic_Tensor_Regression"
PERS_DIR = PROJECT_ROOT / "Personalized_Logistic_Tensor_Regression"

import importlib.util

if str(PERS_DIR) not in sys.path:
    sys.path.insert(0, str(PERS_DIR))
if str(STD_DIR) not in sys.path:
    sys.path.append(str(STD_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

_spec = importlib.util.spec_from_file_location("pers_trainer", PERS_DIR / "trainer.py")
_pers_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pers_trainer)
AdaptivePersonalizedLTR = _pers_trainer.AdaptivePersonalizedLTR
from xai_engine import compute_dual_stream_attribution, predict_probs_batch

st.set_page_config(
    page_title="HF Advanced Therapy CDSS & Dual-Stream XAI",
    page_icon="🫀",
    layout="wide",
)

COL_LABELS_VI = {
    "first48h_BP_mean": "Huyết áp tâm thu TB 48h (mmHg)",
    "first48h_HeartRate_mean": "Nhịp tim TB 48h (bpm)",
    "first48h_Chloride_mean": "Nồng độ Clo máu (mEq/L)",
    "first48h_Sodium_mean": "Nồng độ Natri máu (mEq/L)",
    "anchor_age": "Tuổi (năm)",
    "gender": "Giới tính (M=1, F=0)",
}


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


@st.cache_resource
def load_resources():
    artifact_path = PROJECT_ROOT / "cdss_artifact.pt"
    if not artifact_path.exists():
        st.error(
            "Chưa tìm thấy file `cdss_artifact.pt`. "
            "Hãy chạy lệnh `python export_cdss_model.py` ở thư mục gốc trước khi mở Dashboard."
        )
        st.stop()

    artifact = _safe_torch_load(artifact_path)
    cfg = artifact["model_cfg"]
    emb = artifact["embeddings"]

    model = AdaptivePersonalizedLTR(
        emb,
        scaler_dim=cfg["scaler_dim"],
        rank_r=cfg["rank_r"],
        hyper_hidden=cfg["hyper_hidden"],
    )
    model.load_state_dict(artifact["model_state_dict"])
    model.eval()

    csv_path = PROJECT_ROOT / "mimic_hf_clean.csv"
    df = pd.read_csv(csv_path)
    return df, artifact, model


def encode_icd_list(icd_list, code_to_idx, max_len, pad_idx):
    valid_ids = list(dict.fromkeys([code_to_idx[c] for c in icd_list if c in code_to_idx]))
    arr = np.full(max_len, pad_idx, dtype=np.int64)
    if valid_ids:
        take = valid_ids[:max_len]
        arr[: len(take)] = take
    return arr, valid_ids


def compute_single_causal_history(prev_visit_icd_lists, code_to_idx, embeddings):
    """Tính số lần khám trước N_prev và vector lịch sử nhân quả c_hist (chống rò rỉ tương lai)."""
    n_prev = float(len(prev_visit_icd_lists))
    emb_dim = embeddings.shape[1]
    if len(prev_visit_icd_lists) == 0:
        return np.array([0.0], dtype=np.float32), np.zeros((1, emb_dim), dtype=np.float32)

    visit_vecs = []
    for codes in prev_visit_icd_lists:
        ids = [code_to_idx[c] for c in codes if c in code_to_idx]
        if ids:
            visit_vecs.append(np.mean(embeddings[ids], axis=0))
    if not visit_vecs:
        return np.array([n_prev], dtype=np.float32), np.zeros((1, emb_dim), dtype=np.float32)

    c_hist = np.mean(visit_vecs, axis=0, keepdims=True).astype(np.float32)
    return np.array([n_prev], dtype=np.float32), c_hist


def standardize_labs(raw_vals, medians, means, stds):
    arr = np.asarray(raw_vals, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, medians)
    return ((arr - means) / stds)[None, :].astype(np.float32)


def extract_raw_lab_row(row, scaler_cols, medians):
    vals = []
    for j, col in enumerate(scaler_cols):
        if col == "gender" and "gender" in row:
            vals.append(1.0 if str(row["gender"]).upper() == "M" else 0.0)
        elif col in row and pd.notna(row[col]):
            vals.append(float(row[col]))
        else:
            vals.append(float(medians[j]))
    return vals


# ==================== NẠP TÀI NGUYÊN ====================
df, artifact, model = load_resources()
emb = artifact["embeddings"]
code_to_idx = artifact["code_to_idx"]
idx_to_code = artifact["idx_to_code"]
max_len = artifact["max_len"]
pad_idx = artifact["pad_idx"]
scaler_cols = artifact["scaler_cols"]
sc_medians = artifact["scaler_medians"]
sc_means = artifact["scaler_means"]
sc_stds = artifact["scaler_stds"]
tau_low = float(artifact["tau_low"])
tau_high = float(artifact["tau_high"])
test_pids = set(artifact.get("test_patient_ids", []))

# ==================== HEADER ====================
st.title("🫀 Hệ thống Hỗ trợ Quyết định Lâm sàng (CDSS) & Giải thích Hai luồng (XAI)")
st.caption(
    "Phân tầng chỉ định **Ghép tim / Thiết bị hỗ trợ thất (HT/VAD)** so với **Ổn định / Điều trị nội khoa** "
    "— Mô hình **Adaptive Personalized LTR** (đã hiệu chuẩn xác suất)."
)

# Hiển thị nhanh chỉ số mô hình trên tập Test
m_test = artifact.get("test_metrics", {})
if m_test:
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Test AUROC", f"{m_test.get('AUROC', 0):.4f}")
    mc2.metric("Test AUPRC", f"{m_test.get('AUPRC', 0):.4f}")
    mc3.metric("Calibration ECE", f"{m_test.get('ECE', 0):.4f}")
    mc4.metric("Ngưỡng Hội chẩn HT/VAD", f"≥ {tau_high*100:.1f}%")

# ==================== SIDEBAR: NHẬP HỒ SƠ ====================
st.sidebar.header("📋 Hồ sơ Bệnh nhân (EHR Input)")
patient_mode = st.sidebar.radio(
    "Chế độ nạp dữ liệu:",
    ["Chọn bệnh nhân từ tập Test (MIMIC-IV)", "Nhập ca bệnh mới (Tùy chỉnh)"],
)

actual_label = None
prev_icd_lists = []

if patient_mode == "Chọn bệnh nhân từ tập Test (MIMIC-IV)":
    df_pool = df[df["subject_id"].isin(test_pids)] if test_pids else df
    cohort_filter = st.sidebar.selectbox(
        "Lọc nhanh nhóm bệnh nhân để demo:",
        [
            "Ca chỉ định HT/VAD (label = 1)",
            "Ca ổn định / điều trị nội khoa (label = 0)",
            "Bệnh nhân tái khám nhiều lần (≥ 3 lượt)",
        ],
    )
    if cohort_filter.startswith("Ca chỉ định"):
        pids = df_pool.loc[df_pool["label"] == 1, "subject_id"].unique()
    elif cohort_filter.startswith("Ca ổn định"):
        pos_pids = set(df_pool.loc[df_pool["label"] == 1, "subject_id"].unique())
        pids = [p for p in df_pool["subject_id"].unique() if p not in pos_pids]
    else:
        vc = df_pool["subject_id"].value_counts()
        pids = vc[vc >= 3].index.to_numpy()

    if len(pids) == 0:
        pids = df_pool["subject_id"].unique()

    selected_subj = st.sidebar.selectbox("Mã bệnh nhân (subject_id):", pids[:150])
    p_df = df_pool[df_pool["subject_id"] == selected_subj].reset_index(drop=True)

    # Cho phép chọn lượt khám (mặc định chọn lượt mới nhất để thấy rõ lịch sử cá nhân hóa)
    visit_idx = st.sidebar.slider(
        f"Chọn lượt khám (Tổng cộng {len(p_df)} lượt):",
        min_value=1,
        max_value=len(p_df),
        value=len(p_df),
    ) - 1

    p_row = p_df.iloc[visit_idx]
    actual_label = int(p_row["label"])
    raw_labs = extract_raw_lab_row(p_row, scaler_cols, sc_medians)
    time_elapse = float(p_row["time_elapse_days"]) if pd.notna(p_row.get("time_elapse_days")) else 30.0
    icd_tokens = str(p_row.get("icd_codes", "")).split()

    # Thu thập lịch sử nhân quả từ các lượt khám TRƯỚC lượt hiện tại
    for prev_i in range(visit_idx):
        prev_icd_lists.append(str(p_df.iloc[prev_i].get("icd_codes", "")).split())

    st.sidebar.info(
        f"**Kết cục thực tế EHR:** "
        f"{'🔴 Cần can thiệp HT/VAD (1)' if actual_label == 1 else '🟢 Ổn định / Điều trị thuốc (0)'}\n\n"
        f"**Số lượt khám trước ($N_{{prev}}$):** {len(prev_icd_lists)}"
    )
else:
    raw_labs = []
    for j, col in enumerate(scaler_cols):
        label_vi = COL_LABELS_VI.get(col, col)
        med = float(sc_medians[j])
        if col == "gender":
            g = st.sidebar.selectbox(label_vi, ["M", "F"])
            raw_labs.append(1.0 if g == "M" else 0.0)
        else:
            raw_labs.append(
                float(st.sidebar.number_input(label_vi, value=round(med, 2), step=1.0))
            )

    time_elapse = float(
        st.sidebar.number_input("Số ngày từ lần khám trước (time_elapse_days):", 0.0, 3650.0, 60.0)
    )
    default_codes = "I5023 N184 I2510"
    icd_input = st.sidebar.text_input("Mã ICD lượt khám hiện tại (cách nhau dấu cách):", default_codes)
    icd_tokens = icd_input.split()

    n_prev_manual = st.sidebar.slider("Số lượt khám trước đây (N_prev):", 0, 10, 0)
    if n_prev_manual > 0:
        hist_input = st.sidebar.text_input(
            "Mã ICD tiền sử các lần khám trước (cách nhau dấu cách):",
            "I509 I10 E119",
        )
        prev_tokens = hist_input.split()
        prev_icd_lists = [prev_tokens for _ in range(n_prev_manual)]

# ==================== TIỀN XỬ LÝ & SUY LUẬN ====================
x_vec, valid_ids = encode_icd_list(icd_tokens, code_to_idx, max_len, pad_idx)
X_indices = x_vec[None, :]
lab_feats = standardize_labs(raw_labs, sc_medians, sc_means, sc_stds)
time_feats = np.array([time_elapse], dtype=np.float32)
nv_arr, ch_arr = compute_single_causal_history(prev_icd_lists, code_to_idx, emb)

probs, attrs = compute_dual_stream_attribution(
    model,
    X_indices,
    lab_feats,
    time_feats,
    num_visits=nv_arr,
    c_hist=ch_arr,
    lab_names=scaler_cols,
    pad_idx=pad_idx,
)
risk_score = float(probs[0])
attr = attrs[0]
gamma_val = float(attr["gamma"])

# ==================== HIỂN THỊ KẾT QUẢ CHÍNH ====================
col1, col2 = st.columns([1.05, 1.55])

with col1:
    st.subheader("🎯 Kết luận Hỗ trợ Quyết định (CDSS)")
    risk_pct = risk_score * 100.0

    if risk_score >= tau_high:
        st.error(
            f"### 🔴 CHỈ ĐỊNH HỘI CHẨN GHÉP TIM / HT-VAD\n"
            f"Xác suất tiến triển nặng (đã hiệu chuẩn): **{risk_pct:.1f}%** (Ngưỡng ≥ {tau_high*100:.1f}%)"
        )
        st.markdown(
            "**Khuyến nghị lâm sàng:** Nguy cơ vượt ngưỡng can thiệp. Đề xuất hội chẩn chuyên khoa "
            "suy tim giai đoạn cuối để đánh giá chỉ định ghép tim (HT) hoặc đặt thiết bị hỗ trợ thất (LVAD)."
        )
    elif risk_score >= tau_low:
        st.warning(
            f"### 🟡 NGUY CƠ TRUNG BÌNH — TỐI ƯU ĐIỀU TRỊ NỘI KHOA\n"
            f"Xác suất tiến triển nặng (đã hiệu chuẩn): **{risk_pct:.1f}%** "
            f"(Vùng theo dõi {tau_low*100:.1f}% – {tau_high*100:.1f}%)"
        )
        st.markdown(
            "**Khuyến nghị lâm sàng:** Chưa vượt ngưỡng chỉ định HT/VAD ngay, nhưng cần tối ưu phác đồ "
            "thuốc nội khoa (GDMT), đánh giá lại siêu âm tim / NT-proBNP và rút ngắn lịch tái khám."
        )
    else:
        st.success(
            f"### 🟢 ỔN ĐỊNH — TIẾP TỤC ĐIỀU TRỊ NỘI KHOA (THUỐC)\n"
            f"Xác suất tiến triển nặng (đã hiệu chuẩn): **{risk_pct:.1f}%** (Ngưỡng < {tau_low*100:.1f}%)"
        )
        st.markdown(
            "**Khuyến nghị lâm sàng:** Tình trạng suy tim ổn định, không có chỉ định ghép tim/HT-VAD. "
            "Duy trì điều trị thuốc ngoại trú và theo dõi định kỳ."
        )

    st.markdown("---")
    st.subheader("🧭 Cơ chế Cá nhân hóa (Adaptive Gate γ)")
    st.progress(min(max(gamma_val, 0.0), 1.0))
    st.write(
        f"- **Độ mở van cá nhân hóa ($\\gamma$):** `{gamma_val:.3f}` "
        f"({gamma_val*100:.1f}% cá nhân hóa theo bệnh sử, {(1-gamma_val)*100:.1f}% quy luật quần thể)"
    )
    st.write(f"- **Số lượt khám tiền sử ($N_{{prev}}$):** `{int(nv_arr[0])}` lượt")
    st.write(f"- **Khoảng cách tái khám:** `{int(time_elapse)}` ngày")

    st.markdown("**Thông số lâm sàng đầu vào:**")
    for col, val in zip(scaler_cols, raw_labs):
        lbl = COL_LABELS_VI.get(col, col)
        val_str = ("Nam" if val >= 0.5 else "Nữ") if col == "gender" else f"{val:.1f}"
        st.write(f"- {lbl}: **{val_str}**")

with col2:
    st.subheader("🔍 Giải thích Hai luồng Nội tại (Dual-Stream XAI)")
    st.markdown(
        "Phân rã đóng góp từng mã ICD và chỉ số lâm sàng thành **Rủi ro Tập thể ($\\phi_{\\text{pop}}$)** "
        "và **Độ lệch Cá nhân ($\\phi_{\\text{pers}}$)**."
    )

    rows = []
    for c_id, tot_v in attr["icd_total"].items():
        code_str = idx_to_code.get(c_id, f"ICD_{c_id}")
        rows.append({
            "Yếu tố": f"ICD: {code_str}",
            "Tập thể (φ_pop)": attr["icd_pop"].get(c_id, 0.0),
            "Cá nhân (φ_pers)": attr["icd_pers"].get(c_id, 0.0),
            "Tổng (φ_total)": tot_v,
        })
    for l_name, tot_v in attr["lab_total"].items():
        rows.append({
            "Yếu tố": f"Lab: {l_name}",
            "Tập thể (φ_pop)": attr["lab_pop"].get(l_name, 0.0),
            "Cá nhân (φ_pers)": attr["lab_pers"].get(l_name, 0.0),
            "Tổng (φ_total)": tot_v,
        })

    if rows:
        df_xai = pd.DataFrame(rows)
        df_xai["abs_tot"] = df_xai["Tổng (φ_total)"].abs()
        df_top = df_xai.sort_values("abs_tot", ascending=False).head(12).iloc[::-1]

        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        y_pos = np.arange(len(df_top))
        h = 0.38
        ax.barh(y_pos + h / 2, df_top["Tập thể (φ_pop)"], height=h, color="#2B6CB0", label="Rủi ro Tập thể (φ_pop)")
        ax.barh(y_pos - h / 2, df_top["Cá nhân (φ_pers)"], height=h, color="#DD6B20", label="Độ lệch Cá nhân (φ_pers)")
        ax.axvline(0.0, color="#4A5568", linestyle="--", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_top["Yếu tố"], fontsize=9.5)
        ax.set_xlabel("Đóng góp vào Log-Odds nguy cơ HT/VAD (>0: Tăng nguy cơ | <0: Giảm nguy cơ)")
        ax.set_title("Top yếu tố quyết định chẩn đoán (Phân rã Tập thể vs. Cá nhân)")
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Xem bảng số liệu XAI chi tiết"):
            st.dataframe(
                df_xai.drop(columns=["abs_tot"]).sort_values("Tổng (φ_total)", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Chưa có mã ICD hợp lệ nào nằm trong từ điển của mô hình.")

# ==================== WHAT-IF SIMULATOR ====================
st.markdown("---")
st.subheader("🔬 Công cụ Giả lập Lâm sàng (What-If Simulation)")
st.markdown("Thử thay đổi lịch tái khám, loại bỏ 1 bệnh lý nền hoặc chỉnh chỉ số sinh tồn để kiểm tra phản ứng của mô hình:")

sim_c1, sim_c2, sim_c3 = st.columns(3)
with sim_c1:
    new_time = st.slider("Giả lập số ngày tái khám:", 0, 730, int(min(time_elapse, 730)))
with sim_c2:
    present_codes = [idx_to_code.get(c, str(c)) for c in attr["icd_total"].keys()]
    remove_code_str = st.selectbox("Giả lập kiểm soát / loại bỏ 1 mã ICD:", ["(Không chọn)"] + present_codes)
with sim_c3:
    lab_to_mod = st.selectbox("Giả lập điều chỉnh 1 chỉ số lâm sàng:", ["(Không chọn)"] + scaler_cols)
    new_lab_val = None
    if lab_to_mod != "(Không chọn)":
        idx_m = scaler_cols.index(lab_to_mod)
        new_lab_val = st.number_input(
            f"Giá trị mới cho {lab_to_mod}:", value=float(raw_labs[idx_m]), step=1.0
        )

if st.button("🚀 Chạy Mô phỏng What-If"):
    mod_x = X_indices.copy()
    if remove_code_str != "(Không chọn)" and remove_code_str in code_to_idx:
        mod_x[mod_x == code_to_idx[remove_code_str]] = pad_idx

    mod_raw_labs = list(raw_labs)
    if lab_to_mod != "(Không chọn)" and new_lab_val is not None:
        mod_raw_labs[scaler_cols.index(lab_to_mod)] = float(new_lab_val)

    mod_lab_feats = standardize_labs(mod_raw_labs, sc_medians, sc_means, sc_stds)
    mod_time = np.array([float(new_time)], dtype=np.float32)

    new_risk = float(predict_probs_batch(model, mod_x, mod_lab_feats, mod_time, nv_arr, ch_arr)[0])
    diff_pct = (new_risk - risk_score) * 100.0
    st.info(
        f"📌 **Kết quả What-If:** Xác suất cần can thiệp HT/VAD thay đổi từ "
        f"**{risk_score*100:.2f}%** $\\rightarrow$ **{new_risk*100:.2f}%** "
        f"(Chênh lệch: `{diff_pct:+.2f}%`)."
    )