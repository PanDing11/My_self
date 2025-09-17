import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Đọc dữ liệu
df = pd.read_csv('E:/o D/ThirdYear/HK1_GD2/machine_learing/ml/Nhóm 14/jobs_in_data_official.csv')

# Kiểm tra và loại bỏ các dòng trùng lặp
df.drop_duplicates(inplace=True)

# Khởi tạo LabelEncoders cho từng cột cần mã hóa
label_encoders = {}
for column in ['job_category', 'employee_residence', 'experience_level',
               'employment_type', 'work_setting', 'company_location', 'company_size']:
    le = LabelEncoder()
    df[f"{column}_norm"] = le.fit_transform(df[column])
    label_encoders[column] = le

# Chuẩn bị dữ liệu huấn luyện và thử nghiệm
df_norm = df[['work_year', 'job_category_norm', 'salary_in_usd', 
              'employee_residence_norm', 'experience_level_norm', 
              'employment_type_norm', 'work_setting_norm', 
              'company_location_norm', 'company_size_norm']]
# Chia dữ liệu
X = df_norm.drop(columns=['salary_in_usd'])
y = df_norm['salary_in_usd']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Giảm chiều dữ liệu bằng PCA
pca_lib = PCA(n_components=8)  # Chọn số lượng thành phần chính cần giữ
X_train_pca_lib = pca_lib.fit_transform(X_train_scaled)  # Tính PCA trên X_train
X_test_pca_lib = pca_lib.transform(X_test_scaled)  # Biến đổi X_test theo các thành phần chính

# ------------------------------
# Huấn luyện mô hình Linear Regression
model_lib = LinearRegression()
model_lib.fit(X_train_pca_lib, y_train)

# Dự đoán và đánh giá Linear Regression
y_pred_lib = model_lib.predict(X_test_pca_lib)

# Huấn luyện mô hình Random Forest
forest_model_lib = RandomForestRegressor(n_estimators=100, random_state=42)
forest_model_lib.fit(X_train_pca_lib, y_train)

# Dự đoán và đánh giá Random Forest
y_pred_lib_forest = forest_model_lib.predict(X_test_pca_lib)
# ------------------------------
# Hàm đánh giá mô hình
def evaluation(model_name, y_test, y_pred):
    print(f"\n--- Đánh giá mô hình: {model_name} ---")
    print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
    print("R^2 Score:", r2_score(y_test, y_pred))

# Đánh giá các mô hình
evaluation("Linear Regression", y_test, y_pred_lib)
evaluation("Random Forest Regressor", y_test, y_pred_lib_forest)

# ------------------------------
# Hàm nhập dữ liệu từ người dùng
def get_valid_input(prompt, valid_values):
    while True:
        value = input(f"{prompt} (chọn 1 trong các giá trị sau: {valid_values}): ")
        if value in valid_values:
            return value
        print("Giá trị không hợp lệ! Vui lòng nhập lại.")

def input_data():
    valid_job_categories = df['job_category'].unique()
    valid_employee_residence = df['employee_residence'].unique()
    valid_experience_level = df['experience_level'].unique()
    valid_employment_type = df['employment_type'].unique()
    valid_work_setting = df['work_setting'].unique()
    valid_company_location = df['company_location'].unique()
    valid_company_size = df['company_size'].unique()

    print("Vui lòng nhập thông tin dưới đây để dự đoán mức lương:")
    work_year = int(input("Năm làm việc (ví dụ: 2025): "))
    job_category = get_valid_input("Loại công việc", valid_job_categories)
    employee_residence = get_valid_input("Nơi cư trú của nhân viên", valid_employee_residence)
    experience_level = get_valid_input("Cấp bậc kinh nghiệm", valid_experience_level)
    employment_type = get_valid_input("Loại hình làm việc", valid_employment_type)
    work_setting = get_valid_input("Hình thức làm việc", valid_work_setting)
    company_location = get_valid_input("Địa điểm công ty", valid_company_location)
    company_size = get_valid_input("Quy mô công ty", valid_company_size)

    new_data = pd.DataFrame({
        'work_year': [work_year],
        'job_category': [job_category],
        'employee_residence': [employee_residence],
        'experience_level': [experience_level],
        'employment_type': [employment_type],
        'work_setting': [work_setting],
        'company_location': [company_location],
        'company_size': [company_size]
    })
    return new_data

# Mã hóa dữ liệu mới và dự đoán
def predict_salary(new_data, model_name):
    for col in ['job_category', 'employee_residence', 'experience_level', 
                'employment_type', 'work_setting', 'company_location', 'company_size']:
        le = label_encoders[col]
        new_data[f'{col}_norm'] = le.transform(new_data[col])

    new_data_norm = new_data[['work_year', 'job_category_norm', 'employee_residence_norm',
                              'experience_level_norm', 'employment_type_norm', 
                              'work_setting_norm', 'company_location_norm', 
                              'company_size_norm']]

    X_new_scaled = scaler.transform(new_data_norm)
    X_new_pca = pca_lib.transform(X_new_scaled)

    if model_name == "Linear Regression":
        y_pred_new = model_lib.predict(X_new_pca)
    elif model_name == "Random Forest Regressor":
        y_pred_new = forest_model_lib.predict(X_new_pca)
    else:
        raise ValueError("Model không hợp lệ!")

    print(f"\nDự đoán mức lương (USD) với {model_name}: {y_pred_new[0]:,.2f}")

# ------------------------------
# Nhập dữ liệu từ người dùng và dự đoán
new_data = input_data()
predict_salary(new_data, "Linear Regression")
predict_salary(new_data, "Random Forest Regressor")
