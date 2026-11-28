# Generalized-logistic-tensor-regression (MIMIC-IV Heart Failure)

Cấu trúc thư mục đã được tách riêng hoàn toàn giống hệt GitHub gốc của bài báo (**Standard_Logistic_Tensor_Regression** và **Personalized_Logistic_Tensor_Regression**):

```text
Generalized-logistic-tensor-regression/
├── Personalized_Logistic_Tensor_Regression/
│   ├── load_data.py
│   ├── main_cv.py          # Chạy 10-fold CV cho Personalized LTR (P-LTR)
│   ├── trainer.py          # Huấn luyện Train/Test 80/20 cho Personalized LTR (class Personalized_LTR)
│   ├── utils.py
│   ├── models/
│   └── output/
├── Standard_Logistic_Tensor_Regression/
│   ├── load_data.py
│   ├── main_cv.py          # Chạy 10-fold CV cho Standard LTR (S-LTR)
│   ├── trainer.py          # Huấn luyện Train/Test 80/20 cho Standard LTR (class generic_LTR)
│   ├── utils.py
│   ├── models/
│   └── output/
├── data_temp/
│   ├── sgns_embedding.csv  # Ma trận nhúng SGNS (11479 x 100)
│   └── sgns_row_names.csv  # Danh sách 11.479 mã ICD
├── mimic_hf_clean.csv      # Tập dữ liệu MIMIC-IV Heart Failure (37.750 mẫu)
├── word2vec_sgns.py        # Script tạo ma trận nhúng SGNS
└── readme.md
```

## Hướng dẫn chạy từng mô hình độc lập

### 1. Chạy mô hình Standard LTR (S-LTR)
```bash
cd Standard_Logistic_Tensor_Regression
python trainer.py
# Hoặc chạy 10-fold Cross-Validation:
python main_cv.py
```

### 2. Chạy mô hình Personalized LTR (P-LTR)
```bash
cd Personalized_Logistic_Tensor_Regression
python trainer.py
# Hoặc chạy 10-fold Cross-Validation:
python main_cv.py
```
