import os
import sys
import pickle
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn import preprocessing

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
for search_dir in (
    project_root,
    script_dir,
    os.path.join(project_root, 'Standard_Logistic_Tensor_Regression'),
    os.path.join(project_root, 'Personalized_Logistic_Tensor_Regression'),
):
    if os.path.exists(os.path.join(search_dir, 'utils.py')) or os.path.exists(os.path.join(search_dir, 'load_data.py')):
        if search_dir not in sys.path:
            sys.path.insert(0, search_dir)
        break

import utils
from load_data import load_data_main

print("Loading model and dataset for Cluster Profiling...")
# 1. Tải lại tập dữ liệu (chỉ lấy tập Test để phân tích)
dataset = load_data_main('attention', time_unit='days', embeddings_root=os.path.join(project_root, 'data_temp'))
main_features = dataset['main_features']
lab_features = dataset['lab_features']
time_elapse = dataset['time_elapse']
labels = dataset['labels']
patient_ID = dataset['patient_ID']
word_index = dataset['word_index']

# Tạo từ điển ngược để dịch từ số (index) sang mã ICD (string)
inv_word_index = {v: k for k, v in word_index.items()}

ss_train_test = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=1995)
X_train, X_scaler, X_elapse, y_train, pat, X_test, X_scaler_test, X_elapse_test, y_test, _ = utils.split_dataset(
    ss_train_test, main_features, lab_features, time_elapse, labels, patient_ID, 'patient_wise', index=0
)

# 2. Tải lại mô hình DirLTR vừa train
model_path = os.path.join(script_dir, 'models', 'train_and_test', 'model_DirLTR_MIMIC.mdl')
if not os.path.exists(model_path):
    raise FileNotFoundError(f'Không tìm thấy mô hình tại: {model_path}')

try:
    import trainer
    sys.modules['__main__'].DirPred_LTR = trainer.DirPred_LTR
    sys.modules['__main__'].DirPred_Net = trainer.DirPred_Net
except Exception:
    pass

with open(model_path, 'rb') as f:
    classifier = pickle.load(f)

# 3. Lấy phân phối cụm trên tập Test
probs, _ = classifier.predict_proba(X_test, X_scaler_test, X_elapse_test)
pi_all = classifier.last_pi
assigned_clusters = np.argmax(pi_all, axis=1)
unique_clusters, counts = np.unique(assigned_clusters, return_counts=True)

print("\n" + "="*60)
print("BẢNG PHÂN TÍCH ĐẶC TRƯNG LÂM SÀNG CỦA TỪNG CỤM (PHENOGROUPS)")
print("="*60)

for c_id, cnt in zip(unique_clusters, counts):
    # Lấy index của các bệnh nhân thuộc cụm này
    idx_in_cluster = np.where(assigned_clusters == c_id)[0]
    
    # Tính Tỷ lệ Biến cố (Event Rate = Tỷ lệ label == 1)
    event_rate = np.mean(y_test[idx_in_cluster]) * 100
    
    # Tính thời gian tái khám trung bình (chưa bị log)
    avg_time = np.mean(X_elapse_test[idx_in_cluster])
    
    # Tìm Top 5 mã ICD xuất hiện nhiều nhất trong cụm này
    codes_in_cluster = X_test[idx_in_cluster].flatten()
    codes_in_cluster = codes_in_cluster[codes_in_cluster >= 0] # Lọc bỏ padding -1
    
    # Ánh xạ từ số sang chữ
    code_strs = [inv_word_index.get(c, "Unknown") for c in codes_in_cluster]
    top_5_codes = [code for code, freq in Counter(code_strs).most_common(5)]
    
    print(f"\n🚀 CỤM {c_id} (Chiếm {cnt/len(X_test)*100:.1f}% | {cnt} lượt khám):")
    print(f"   - Tỷ lệ ca nặng (Cần ghép tim/LVAD): {event_rate:.2f}%")
    print(f"   - Khoảng cách tái khám trung bình:   {avg_time:.1f} ngày")
    print(f"   - Top 5 bệnh đồng mắc (Mã ICD):      {', '.join(top_5_codes)}")