import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv('E:/o D/ThirdYear/HK1_GD2/machine_learing/ml/NHÓM 14/jobs_in_data_official.csv')
# @title
# Kiểm tra các dòng trùng lặp
# duplicate_rows = df[df.duplicated()]

# In ra các dòng trùng lặp
# if not duplicate_rows.empty:
#     print("Tổng số các dòng trùng lặp:")
#     print(duplicate_rows.shape)
# else:
#     print("Không có dòng trùng lặp nào.")
# @title
# Xóa các dòng dữ liệu trùng lặp
df.drop_duplicates(inplace=True)
# df.info()

label_encoders = {}
# Khâu làm sạch dữ liệu
# print(df['job_category'].unique())
label_encoder1 = LabelEncoder()
df['job_category_norm'] = label_encoder1.fit_transform(df['job_category'])
label_encoders['job_category'] = label_encoder1
# df['job_category_norm'].head(5)

# print(df['employee_residence'].unique())
label_encoder2 = LabelEncoder()
df['employee_residence_norm'] = label_encoder2.fit_transform(df['employee_residence'])
label_encoders['employee_residence'] = label_encoder2
# df['employee_residence_norm'].head(5)

# print(df['experience_level'].unique())
label_encoder3 = LabelEncoder()
df['experience_level_norm'] = label_encoder3.fit_transform(df['experience_level'])
label_encoders['experience_level'] = label_encoder3
# df['experience_level_norm'].head(5)

# print(df['employment_type'].unique())
label_encoder4 = LabelEncoder()
df['employment_type_norm'] = label_encoder4.fit_transform(df['employment_type'])
label_encoders['employment_type'] = label_encoder4
# df['employment_type_norm'].head(5)

# print(df['work_setting'].unique())
label_encoder5 = LabelEncoder()
df['work_setting_norm'] = label_encoder5.fit_transform(df['work_setting'])
label_encoders['work_setting'] = label_encoder5
# df['work_setting_norm'].head(5)

# print(df['company_location'].unique())
label_encoder6 = LabelEncoder()
df['company_location_norm'] = label_encoder6.fit_transform(df['company_location'])
label_encoders['company_location'] = label_encoder6
# df['company_location_norm'].head(5)

# print(df['company_size'].unique())
label_encoder7 = LabelEncoder()
df['company_size_norm'] = label_encoder7.fit_transform(df['company_size'])
label_encoders['company_size'] = label_encoder7
# df['company_size_norm'].head(5)


df_norm = df[['work_year', 'job_category_norm', 'salary_in_usd', 'employee_residence_norm',
              'experience_level_norm', 'employment_type_norm', 'work_setting_norm',
              'company_location_norm', 'company_size_norm']]

X_train, X_test, y_train, y_test = train_test_split(df_norm.drop(columns=['salary_in_usd']), df_norm['salary_in_usd'], test_size=0.2, random_state=43)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled

pca = PCA()
pca.fit(X_train_scaled)

# Hiển thị tỷ lệ phương sai giải thích
explained_variance_ratio = pca.explained_variance_ratio_

# Vẽ biểu đồ tỷ lệ phương sai giải thích
plt.figure(figsize=(8, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o')
plt.xlabel('Số thành phần chính')
plt.ylabel('Tỷ lệ phương sai giải thích')
plt.title('Tỷ lệ phương sai giải thích của các thành phần chính')
# plt.show()

# Tính tổng phương sai giải thích theo số thành phần chọn
cumulative_variance = explained_variance_ratio.cumsum()
print('Tổng phương sai: ', cumulative_variance)

# Chọn số thành phần sao cho tổng phương sai giải thích >= 90% hoặc 95%
n_components_optimal = next(i for i, total in enumerate(cumulative_variance) if total >= 0.95) + 1
print(f"Số thành phần chính tối ưu là: {n_components_optimal}")

class PCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.explained_variance = None

    def fit(self, X):
        # Step 1: Standardize the data (subtract the mean)
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean

        # Step 2: Compute the covariance matrix
        cov_matrix = np.cov(X_centered, rowvar=False)

        # Step 3: Compute the eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

        # Step 4: Sort the eigenvalues and corresponding eigenvectors
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]

        # Step 5: Select the top n_components
        self.components = eigenvectors[:, :self.n_components]

        # Calculate explained variance
        total_variance = np.sum(eigenvalues)
        self.explained_variance = eigenvalues[:self.n_components] / total_variance

    def transform(self, X):
        # Step 6: Project the data onto the selected components
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

    def plot_explained_variance(self, title="Figure 1: PCA Explained Variance"):
        # Create labels for each principal component
        labels = [f'PCA{i+1}' for i in range(self.n_components)]

        # Create a bar plot for explained variance
        plt.figure(figsize=(8, 6))
        plt.bar(range(1, self.n_components + 1), self.explained_variance, alpha=0.7, align='center', color='blue', tick_label=labels)
        plt.xlabel('Principal Component')
        plt.ylabel('Explained Variance Ratio')
        plt.title('Explained Variance by Principal Components')
        plt.title(title)  # Đặt tiêu đề biểu đồ
        plt.show()

pca_new = PCA(n_components=7)
pca_new.fit(X_train_scaled)
X_train_pca_new = pca_new.transform(X_train_scaled)
X_test_pca_new = pca_new.transform(X_test_scaled)
pca_new = pca_new.plot_explained_variance()

def evalution(y_test, y_pred):
  print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
  print("R^2 Score:", r2_score(y_test, y_pred))
  
class LinearRegressionNew:
    # Hàm khởi tạo
    def __init__(self):
        self.theta = None

    def fit(self, X, y):
        """
        Huấn luyện mô hình Linear Regression bằng cách tính toán tham số theta.
        X: Dữ liệu đầu vào, kiểu (n_samples, n_features)
        y: Mảng giá trị mục tiêu, kiểu (n_samples,)
        """
        # Thêm cột 1 vào X để tính hệ số chệch (intercept)
        X_b = np.c_[np.ones((X.shape[0], 1)), X]  # (n_samples, n_features+1)

        # Tính toán tham số theta bằng công thức OLS
        self.theta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
        
    def predict(self, X):
        """
        Dự đoán đầu ra cho dữ liệu đầu vào X.
        X: Dữ liệu đầu vào, kiểu (n_samples, n_features)
        """
        X_b = np.c_[np.ones((X.shape[0], 1)), X]  # Thêm cột 1 cho hệ số chệch
        return X_b.dot(self.theta)

    def plot(self, X, y, title="Figure 2: Linear Regression"):
        """
        Vẽ đồ thị hồi quy tuyến tính.
            """
        if X.ndim > 1:
            # Nếu X có nhiều chiều, chọn cột đầu tiên để vẽ
            X_plot = X[:, 0]
        else:
            X_plot = X
        
        plt.scatter(X_plot, y, color='blue', label='Data')
        plt.plot(X_plot, self.predict(X), color='red', label='Regression Line')
        plt.xlabel('Feature')
        plt.ylabel('Target')
        plt.title(title)  # Đặt tiêu đề biểu đồ
        plt.legend()
        plt.show()

        
# Khởi tạo và huấn luyện mô hình Linear Regression
model_lr_pca_new = LinearRegressionNew()
model_lr_pca_new.fit(X_train_pca_new, y_train)

# Dự đoán
y_pred_lr_pca_new = model_lr_pca_new.predict(X_test_pca_new)

# Vẽ đồ thị hồi quy tuyến tính
model_lr_pca_new.plot(X_test_pca_new, y_test)


print("Linear Tự Code và Pca Tự Code")
evalution(y_test, y_pred_lr_pca_new)

class DecisionTreeRegressorCustom:
    def __init__(self, max_depth=None, min_samples_split=2):
        """
        Khởi tạo mô hình Decision Tree Regression.
        max_depth: Độ sâu tối đa của cây.
        min_samples_split: Số lượng mẫu tối thiểu để tiếp tục tách nút.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        """
        Huấn luyện cây quyết định trên dữ liệu đầu vào.
        """
        self.tree = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        """
        Đệ quy xây dựng cây quyết định.
        """
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split or (self.max_depth is not None and depth >= self.max_depth):
            return {'value': np.mean(y)}

        # Tìm split tốt nhất
        best_split = self._find_best_split(X, y, n_features)
        if best_split['score'] == float('inf'):
            return {'value': np.mean(y)}

        # Chia dữ liệu thành hai nhánh con
        left_indices = best_split['left_indices']
        right_indices = best_split['right_indices']
        left_subtree = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right_subtree = self._build_tree(X[right_indices], y[right_indices], depth + 1)

        return {'feature_index': best_split['feature_index'],
                'threshold': best_split['threshold'],
                'left': left_subtree,
                'right': right_subtree}

    def _find_best_split(self, X, y, n_features):
        """
        Tìm split tốt nhất dựa trên phương pháp giảm phương sai.
        """
        best_split = {'score': float('inf')}
        for feature_index in range(n_features):
            thresholds = np.unique(X[:, feature_index])
            for threshold in thresholds:
                left_indices = np.where(X[:, feature_index] <= threshold)[0]
                right_indices = np.where(X[:, feature_index] > threshold)[0]

                if len(left_indices) == 0 or len(right_indices) == 0:
                    continue

                # Tính toán phương sai sau khi chia tách
                score = self._variance_reduction(y, left_indices, right_indices)
                if score < best_split['score']:
                    best_split = {
                        'feature_index': feature_index,
                        'threshold': threshold,
                        'left_indices': left_indices,
                        'right_indices': right_indices,
                        'score': score
                    }
        return best_split

    def _variance_reduction(self, y, left_indices, right_indices):
        """
        Tính toán giảm phương sai sau khi chia tách dữ liệu.
        """
        y_left, y_right = y[left_indices], y[right_indices]
        n = len(y)
        n_left, n_right = len(y_left), len(y_right)
        variance = (n_left / n) * np.var(y_left) + (n_right / n) * np.var(y_right)
        return variance

    def predict(self, X):
        """
        Dự đoán giá trị cho dữ liệu đầu vào.
        """
        return np.array([self._predict_sample(x, self.tree) for x in X])

    def _predict_sample(self, x, tree):
        """
        Dự đoán cho một mẫu đơn lẻ bằng cách duyệt cây quyết định.
        """
        if 'value' in tree:
            return tree['value']

        feature_index = tree['feature_index']
        threshold = tree['threshold']
        if x[feature_index] <= threshold:
            return self._predict_sample(x, tree['left'])
        else:
            return self._predict_sample(x, tree['right'])


class RandomForestRegressorCustom:
    def __init__(self, n_estimators=10, max_depth=None, min_samples_split=2):
        """
        Khởi tạo mô hình Random Forest Regression.
        n_estimators: Số lượng cây trong rừng.
        max_depth: Độ sâu tối đa của mỗi cây.
        min_samples_split: Số lượng mẫu tối thiểu để tiếp tục tách nút.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []

    def _bootstrap_sample(self, X, y):
        """
        Tạo một tập dữ liệu mẫu ngẫu nhiên bằng phương pháp bootstrap.
        """
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
      """
      Huấn luyện mô hình Random Forest.
      """
      # Chuyển dữ liệu về dạng numpy.ndarray nếu là pandas DataFrame hoặc Series
      if not isinstance(X, np.ndarray):
          X = X.values
      if not isinstance(y, np.ndarray):
          y = y.values

      for _ in range(self.n_estimators):
          X_sample, y_sample = self._bootstrap_sample(X, y)
          tree = DecisionTreeRegressorCustom(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
          tree.fit(X_sample, y_sample)
          self.trees.append(tree)

    def predict(self, X):
        """
        Dự đoán giá trị trung bình của các cây.
        """
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        return np.mean(tree_preds, axis=0)

forest_custom_model_lib_pca = RandomForestRegressorCustom(n_estimators=10, max_depth=5, min_samples_split=3)
forest_custom_model_lib_pca.fit(X_train_pca_new, y_train)
y_pred_lib_forest_custom_new = forest_custom_model_lib_pca.predict(X_test_pca_new)
# print('trong so la', y_pred_lib_forest_custom_new)
# # In ra số lượng cây trong Random Forest
# print(f"Số lượng cây trong Random Forest: {len(forest_custom_model_lib_pca.trees)}")
print("RF Lib và PCA Tự Code")
evalution(y_test, y_pred_lib_forest_custom_new)

# # Vẽ biểu đồ cho Random Forest
# plt.figure(figsize=(10, 6))
# plt.scatter(y_test, y_pred_lib_forest_custom_new, color='green', label='Dự đoán Random Forest')
# plt.plot(y_test, y_test, color='red', label='Đường chuẩn')
# plt.xlabel('Giá trị thực tế')
# plt.ylabel('Giá trị dự đoán')
# plt.title('Biểu đồ Random Forest')
# plt.legend()
# plt.grid()
# plt.show()

# # Vẽ biểu đồ histogram cho mức lương
# plt.figure(figsize=(10, 6))
# plt.hist(df['salary_in_usd'], bins=30, color='blue', alpha=0.7)
# plt.title('Phân phối mức lương (USD)')
# plt.xlabel('Mức lương (USD)')
# plt.ylabel('Số lượng')
# plt.grid(axis='y', alpha=0.75)
# plt.show()

# Hàm nhập dữ liệu từ người dùng

# Danh sách các giá trị hợp lệ
valid_job_categories = [
    'Data Engineering', 'Data Architecture and Modeling', 'Data Science and Research',
    'Machine Learning and AI', 'Data Analysis', 'Leadership and Management',
    'BI and Visualization', 'Data Quality and Operations', 'Data Management and Strategy',
    'Cloud and Database'
]

valid_employee_residence = [
    'Germany', 'United States', 'United Kingdom', 'Canada', 'Spain', 'Ireland',
    'South Africa', 'Poland', 'France', 'Netherlands', 'Luxembourg', 'Lithuania',
    'Portugal', 'Gibraltar', 'Australia', 'Colombia', 'Ukraine', 'Slovenia',
    'Romania', 'Greece', 'India', 'Latvia', 'Mauritius', 'Russia', 'Italy',
    'South Korea', 'Estonia', 'Czech Republic', 'Brazil', 'Qatar', 'Kenya',
    'Denmark', 'Ghana', 'Sweden', 'Turkey', 'Switzerland', 'Andorra', 'Ecuador',
    'Mexico', 'Israel', 'Nigeria', 'Saudi Arabia', 'Argentina', 'Japan',
    'Central African Republic', 'Finland', 'Singapore', 'Croatia', 'Armenia',
    'Bosnia and Herzegovina', 'Pakistan', 'Iran', 'Bahamas', 'Austria',
    'Puerto Rico', 'American Samoa', 'Thailand', 'Philippines', 'Belgium', 'Egypt',
    'Indonesia', 'United Arab Emirates', 'Malaysia', 'Honduras', 'Algeria', 'Iraq',
    'China', 'New Zealand', 'Moldova', 'Malta'
]

valid_experience_level = ['Mid-level', 'Senior', 'Executive', 'Entry-level']
valid_employment_type = ['Full-time', 'Part-time', 'Contract', 'Freelance']
valid_work_setting = ['Hybrid', 'In-person', 'Remote']
valid_company_location = valid_employee_residence
valid_company_size = ['L', 'M', 'S']

# Hàm thu thập dữ liệu từ người dùng
def get_valid_input(prompt, valid_values):
    """Yêu cầu người dùng nhập giá trị hợp lệ"""
    while True:
        value = input(f"{prompt} (chọn 1 trong các giá trị sau: {valid_values}): ")
        if value in valid_values:
            return value
        print("Giá trị không hợp lệ! Vui lòng nhập lại.")

def input_data():
    """Thu thập thông tin từ người dùng"""
    print("\n--- Nhập thông tin để dự đoán mức lương ---")
    work_year = int(input("Năm làm việc (ví dụ: 2025): "))
    job_category = get_valid_input("Loại công việc", valid_job_categories)
    employee_residence = get_valid_input("Nơi cư trú của nhân viên", valid_employee_residence)
    experience_level = get_valid_input("Cấp bậc kinh nghiệm", valid_experience_level)
    employment_type = get_valid_input("Loại hình làm việc", valid_employment_type)
    work_setting = get_valid_input("Hình thức làm việc", valid_work_setting)
    company_location = get_valid_input("Địa điểm công ty", valid_company_location)
    company_size = get_valid_input("Quy mô công ty", valid_company_size)

    # Tạo DataFrame từ dữ liệu nhập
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

# Hàm mã hóa và dự đoán
def predict_salary(new_data, label_encoders, scaler, pca, trained_model):
    """Mã hóa dữ liệu mới và sử dụng mô hình để dự đoán"""
    for col in ['job_category', 'employee_residence', 'experience_level',
                'employment_type', 'work_setting', 'company_location', 'company_size']:
        le = label_encoders[col]  # Lấy LabelEncoder tương ứng
        known_labels = set(le.classes_)  # Lấy danh sách các nhãn đã biết
        new_data[f'{col}_norm'] = [le.transform([val])[0] if val in known_labels else -1 for val in new_data[col]]

    # Chọn các cột đã được mã hóa cho mô hình dự đoán
    new_data_norm = new_data[['work_year', 'job_category_norm', 'employee_residence_norm',
                              'experience_level_norm', 'employment_type_norm', 'work_setting_norm',
                              'company_location_norm', 'company_size_norm']]

    # Chuẩn hóa dữ liệu
    X_new_scaled = scaler.transform(new_data_norm)

    # Giảm chiều dữ liệu bằng PCA
    X_new_pca = pca.transform(X_new_scaled)

    # Dự đoán mức lương
    y_pred = trained_model.predict(X_new_pca)

    print(f"\nDự đoán mức lương (USD): {y_pred[0]:,.2f}")

# ------------------------------
# Sử dụng chương trình
# Giả định rằng `label_encoders`, `scaler`, `pca`, và `forest_model` đã được huấn luyện từ trước
# Thay `forest_custom_model_lib_pca` bằng mô hình đã huấn luyện.
new_data = input_data()  # Thu thập dữ liệu từ người dùng
predict_salary(new_data, label_encoders, scaler, pca, forest_custom_model_lib_pca)