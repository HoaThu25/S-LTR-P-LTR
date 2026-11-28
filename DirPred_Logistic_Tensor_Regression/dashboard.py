import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn import preprocessing

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import utils
from load_data import load_data_main


def _register_pickle_compatibility():
    """Fix models trained as a script: pickle stores classes under __main__."""
    try:
        import trainer
    except Exception:
        return

    main_module = sys.modules.get('__main__')
    if main_module is None:
        return

    for name in ('DirPred_Net', 'DirPred_LTR'):
        if hasattr(trainer, name) and not hasattr(main_module, name):
            setattr(main_module, name, getattr(trainer, name))


def _load_classifier(model_path):
    _register_pickle_compatibility()
    with open(model_path, 'rb') as f:
        return pickle.load(f)

# --- Cấu hình giao diện Streamlit ---
st.set_page_config(page_title="DirLTR CDSS Dashboard", layout="wide")
st.title("🧬 DirLTR: Heart Failure Clinical Decision Support System")
st.markdown("*Multi-level Explainable AI with Dirichlet Process Predictive Clustering*")

@st.cache_resource
def load_model_and_data():
    # Load Model
    model_path = BASE_DIR / 'models' / 'train_and_test' / 'model_DirLTR_MIMIC.mdl'
    classifier = _load_classifier(model_path)

    # Load Data (Test Set)
    embeddings_root = (BASE_DIR.parent / 'data_temp').as_posix()
    dataset = load_data_main('attention', time_unit='days', embeddings_root=embeddings_root)
    ss_train_test = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=1995)
    X_train, X_scaler, X_elapse, y_train, pat, X_test, X_scaler_test, X_elapse_test, y_test, pat_test = utils.split_dataset(
        ss_train_test, dataset['main_features'], dataset['lab_features'], dataset['time_elapse'],
        dataset['labels'], dataset['patient_ID'], 'patient_wise', index=0
    )

    lab_scaler = preprocessing.StandardScaler().fit(X_scaler)
    X_scaler_test = lab_scaler.transform(X_scaler_test)
    X_elapse_test = np.log1p(X_elapse_test)

    inv_word_index = {v: k for k, v in dataset['word_index'].items()}
    return classifier, X_test, X_scaler_test, X_elapse_test, y_test, pat_test, inv_word_index

classifier, X_test, X_scaler_test, X_elapse_test, y_test, pat_test, inv_word_index = load_model_and_data()

# --- Sidebar: Chọn bệnh nhân ---
st.sidebar.header("Patient Selection")
# Lọc ra những bệnh nhân có rủi ro cao để demo cho đẹp
sample_indices = np.where(y_test == 1)[0][:15].tolist() + np.where(y_test == 0)[0][:15].tolist()
selected_idx = st.sidebar.selectbox("Select Patient Record (Index):", sample_indices)

patient_id = pat_test[selected_idx]
true_label = "High Risk (HT/LVAD)" if y_test[selected_idx] == 1 else "Stable"
st.sidebar.write(f"**Patient ID:** {patient_id}")
st.sidebar.write(f"**True Ground Truth:** {true_label}")

# --- Mô phỏng What-If (Can thiệp thời gian) ---
st.sidebar.markdown("---")
st.sidebar.header("What-If Simulator")
added_days = st.sidebar.slider("Delay Follow-up (Days):", min_value=0, max_value=365, value=0, step=10)

# --- Trích xuất dữ liệu bệnh nhân hiện tại ---
x_i = X_test[selected_idx:selected_idx+1]
x_s_i = X_scaler_test[selected_idx:selected_idx+1]
# Xử lý What-if thời gian (Đảo ngược log1p, cộng ngày, rồi log1p lại)
original_days = np.expm1(X_elapse_test[selected_idx])
simulated_time = np.log1p(original_days + added_days).reshape(1,)

# --- Dự đoán bằng DirLTR ---
classifier.estimator.eval()
with torch.no_grad():
    inputs = torch.from_numpy(x_i).long().to('cpu') # Chạy CPU cho Dashboard
    scaler = torch.from_numpy(x_s_i).float().to('cpu')
    time_val = torch.from_numpy(simulated_time).float().to('cpu')
    
    out, alpha, beta, pi_cluster, _, _, _, _, _ = classifier.estimator(inputs, scaler, time_val)
    prob = torch.nn.functional.softmax(out, dim=1)[0, 1].item() * 100
    
    alpha_np = alpha.squeeze().numpy()
    beta_np = beta.squeeze().numpy()
    pi_np = pi_cluster.squeeze().numpy()

# --- GIAO DIỆN CHÍNH ---
col1, col2, col3 = st.columns(3)
col1.metric("Predicted HF Severity Risk", f"{prob:.1f}%", delta=f"{added_days} days delayed", delta_color="inverse")
assigned_cluster = np.argmax(pi_np)
col2.metric("Assigned Phenogroup", f"Cluster {assigned_cluster}")
col3.metric("Follow-up Time", f"{original_days + added_days:.0f} days")

st.markdown("---")
col_left, col_right = st.columns((1, 1))

# Biểu đồ 1: Level 2 XAI - Phân bố cụm kiểu hình (Dirichlet Process)
with col_left:
    st.subheader("Level 2 XAI: Dynamic Phenotype Distribution")
    fig, ax = plt.subplots(figsize=(6, 4))
    active_clusters = [0, 1] # Chỉ hiển thị các cụm có xác suất đáng kể
    pi_active = [pi_np[i]*100 for i in active_clusters]
    df_cluster = pd.DataFrame({
        'Cluster': [f'Cluster {i}' for i in active_clusters],
        'Probability': pi_active,
    })

    sns.barplot(data=df_cluster, x='Cluster', y='Probability', palette='Blues_d', ax=ax, dodge=False)
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 100)
    for i, p in enumerate(pi_active):
        ax.text(i, p + 2, f"{p:.1f}%", ha='center', fontweight='bold')
    st.pyplot(fig)
    if assigned_cluster == 0:
        st.warning("⚠️ **Cluster 0 Profile:** High-risk phenotype associated with Atrial Fibrillation (42731) and Hypertension.")
    else:
        st.info("ℹ️ **Cluster 1 Profile:** General metabolic HF phenotype.")

# Biểu đồ 2: Level 1 XAI - Đóng góp của Mã ICD (SAB-LTR)
with col_right:
    st.subheader("Level 1 XAI: Bilinear ICD Code Attribution")
    
    valid_codes_idx = x_i[0][x_i[0] >= 0]
    code_names = [inv_word_index.get(idx, f"Code_{idx}") for idx in valid_codes_idx]
    
    # Tính đóng góp song tuyến tính: phi = alpha * beta
    phi = alpha_np[:len(valid_codes_idx)] * beta_np[:len(valid_codes_idx)]
    
    if len(code_names) > 0:
        df_xai = pd.DataFrame({'ICD Code': code_names, 'Risk Contribution': phi})
        df_xai = df_xai.sort_values(by='Risk Contribution', ascending=True).tail(10) # Top 10 mã
        
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        colors = ['red' if x > 0 else 'green' for x in df_xai['Risk Contribution']]
        ax2.barh(df_xai['ICD Code'], df_xai['Risk Contribution'], color=colors)
        ax2.set_xlabel("Contribution Score (ϕ = α × β)")
        st.pyplot(fig2)
    else:
        st.write("No medical codes available for this visit.")