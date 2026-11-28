
import pandas as pd
from pathlib import Path

# ==========================================
# 1. ĐƯỜNG DẪN FILE
# ==========================================

FILE_PATH = Path("mimic_hf_clean.csv")

if not FILE_PATH.exists():
    raise FileNotFoundError(
        f"Không tìm thấy file: {FILE_PATH.resolve()}"
    )

# ==========================================
# 2. ĐỌC DỮ LIỆU
# ==========================================

df = pd.read_csv(FILE_PATH)

print("=" * 60)
print("1. THÔNG TIN TỔNG QUAN")
print("=" * 60)

print("Kích thước dữ liệu:", df.shape)
print("Số bệnh nhân:", df["subject_id"].nunique())
print("Số lượt nhập viện:", df["hadm_id"].nunique())

print("\nCác cột:")
print(df.columns.tolist())

# ==========================================
# 3. KIỂM TRA TRÙNG LẶP
# ==========================================

print("\n" + "=" * 60)
print("2. KIỂM TRA TRÙNG LẶP")
print("=" * 60)

print(
    "Số dòng trùng hoàn toàn:",
    df.duplicated().sum()
)

print(
    "Số hadm_id trùng:",
    df["hadm_id"].duplicated().sum()
)

print(
    "Số subject_id:",
    df["subject_id"].duplicated().sum()
)

# ==========================================
# 4. SỐ LẦN NHẬP VIỆN CỦA MỖI BỆNH NHÂN
# ==========================================

print("\n" + "=" * 60)
print("3. SỐ LẦN NHẬP VIỆN")
print("=" * 60)

visits = (
    df.groupby("subject_id")["hadm_id"]
    .nunique()
)

print(visits.describe())

for n in [1, 2, 3, 4, 5, 10, 15, 20]:
    print(
        f"Bệnh nhân có ít nhất {n} lần nhập viện:",
        (visits >= n).sum()
    )

# Phân bố số lần nhập viện
distribution = (
    visits.value_counts()
    .sort_index()
)

print("\nPhân bố:")
print(distribution.to_string())

# ==========================================
# 5. KIỂM TRA THỜI GIAN
# ==========================================

print("\n" + "=" * 60)
print("4. KHOẢNG CÁCH GIỮA CÁC LẦN NHẬP VIỆN")
print("=" * 60)

df["admittime"] = pd.to_datetime(
    df["admittime"], errors="coerce"
)

df = df.sort_values(
    ["subject_id", "admittime"]
)

df["previous_admittime"] = (
    df.groupby("subject_id")["admittime"]
    .shift(1)
)

df["gap_days"] = (
    df["admittime"] - df["previous_admittime"]
).dt.total_seconds() / 86400

gaps = df["gap_days"].dropna()

if len(gaps) > 0:
    print(gaps.describe())

    print("\nTrung vị:", gaps.median(), "ngày")
    print("Trung bình:", gaps.mean(), "ngày")
else:
    print("Không có khoảng cách giữa các lần nhập viện.")

# ==========================================
# 6. KIỂM TRA NHÃN DỰ ĐOÁN
# ==========================================

print("\n" + "=" * 60)
print("5. PHÂN BỐ LABEL")
print("=" * 60)

if "label" in df.columns:
    print(df["label"].value_counts(dropna=False))
    print("\nTỷ lệ label:")
    print(df["label"].value_counts(normalize=True))
else:
    print("Không có cột label.")

# ==========================================
# 7. KIỂM TRA MỘT SỐ BỆNH NHÂN
# ==========================================

print("\n" + "=" * 60)
print("6. VÍ DỤ LỊCH SỬ BỆNH NHÂN")
print("=" * 60)

sample_ids = visits.sort_values(
    ascending=False
).head(5).index

columns = [
    "subject_id",
    "hadm_id",
    "admittime",
    "dischtime",
    "gap_days",
    "label"
]

columns = [c for c in columns if c in df.columns]

print(
    df[df["subject_id"].isin(sample_ids)][columns]
    .to_string(index=False)
)

# ==========================================
# 8. LƯU KẾT QUẢ
# ==========================================

OUTPUT_DIR = Path("clean_data_audit")
OUTPUT_DIR.mkdir(exist_ok=True)

visits.rename("number_of_visits").to_csv(
    OUTPUT_DIR / "patient_visit_counts.csv"
)

distribution.rename_axis(
    "number_of_visits"
).to_csv(
    OUTPUT_DIR / "visit_distribution.csv"
)

df.to_csv(
    OUTPUT_DIR / "clean_data_with_time_gaps.csv",
    index=False
)

print("\nĐÃ HOÀN THÀNH!")
print("Kết quả lưu tại:", OUTPUT_DIR.resolve())
