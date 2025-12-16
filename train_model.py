import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
from tabulate import tabulate
import warnings
import joblib

# --------------------------
# CẤU HÌNH BAN ĐẦU
# --------------------------
warnings.filterwarnings('ignore')
pd.options.display.float_format = '{:,.4f}'.format

FILE_NAME = 'construction_extended_500_PLUS_Du_doan_Cai_tien.csv'
TARGET_VARIABLE = 'Chi_phi_tuan_thu_DU_DOAN_CAI_TIEN'
# Giữ nguyên tên file lưu trữ để tiếp tục quy trình triển khai ứng dụng
XGB_MODEL_FILE = 'model_xgboost_app.pkl'
SCALER_FILE = 'scaler_app.pkl'
FEATURES_FILE = 'features_app.pkl'

print("--- Bắt đầu Quy trình Huấn luyện và Lưu trữ Mô hình XGBoost (Cải tiến Rủi ro) ---")

# 1. TẢI VÀ LÀM SẠCH DỮ LIỆU CƠ BẢN
try:
    df = pd.read_csv(FILE_NAME)
    df.columns = df.columns.str.strip()
except FileNotFoundError:
    print(f"LỖI: Không tìm thấy file '{FILE_NAME}'. Vui lòng kiểm tra lại đường dẫn.")
    exit()

# Xử lý thiếu/lỗi cơ bản (Dùng median imputation)
numerical_cols_base = ['Dien_tich', 'Kinh_phi_nha_thau', 'Chat_luong_VL',
                       'Thoi_gian_thuc_te', 'Thoi_gian_thiet_ke_planned',
                       'Thoi_gian_thi_cong_planned']
for col in numerical_cols_base + [TARGET_VARIABLE]:
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        if col == 'Dien_tich':
            df.loc[df[col] <= 0, col] = median_val

# 2. KỸ THUẬT TÍNH NĂNG (FEATURE ENGINEERING) - ĐÃ BỔ SUNG RỦI RO
df_featured = df.copy()

# A. TÍNH NĂNG GỐC ĐÃ TỐI ƯU
# Tỷ lệ chi phí nhà thầu trên diện tích
df_featured['Ty_le_kinh_phi_tren_DT'] = df_featured['Kinh_phi_nha_thau'] / df_featured['Dien_tich'].replace(0, 1)
median_ratio = df_featured['Ty_le_kinh_phi_tren_DT'].replace([np.inf, -np.inf], np.nan).median()
df_featured['Ty_le_kinh_phi_tren_DT'] = df_featured['Ty_le_kinh_phi_tren_DT'].replace([np.inf, -np.inf, np.nan],
                                                                                      median_ratio)
# Chênh lệch thời gian
df_featured['Chenh_lech_TG'] = df_featured['Thoi_gian_thuc_te'] - df_featured['Thoi_gian_thi_cong_planned']
# Tổng thời gian kế hoạch
df_featured['Tong_TG_Ke_hoach'] = df_featured['Thoi_gian_thiet_ke_planned'] + df_featured['Thoi_gian_thi_cong_planned']
# Chỉ số Biến động Kinh phí (Rủi ro lạm phát theo thời gian)
df_featured['Rui_ro_Bien_dong'] = df_featured['Kinh_phi_nha_thau'] * np.sqrt(df_featured['Thoi_gian_thuc_te']) / 1000
# Chỉ số Bất ổn Kế hoạch
df_featured['Bat_on_Ke_hoach_Ty_le'] = df_featured['Chenh_lech_TG'] / df_featured['Tong_TG_Ke_hoach'].replace(0, 1)
# Chỉ số Chất lượng Tương tác Chi phí
df_featured['Chat_luong_Kinh_phi_Tuong_tac'] = df_featured['Chat_luong_VL'] * df_featured['Kinh_phi_nha_thau']


# B. TÍNH NĂNG CẢI TIẾN - ĐẠI DIỆN RỦI RO LỚN (Đã bổ sung)
# Tính năng Rủi ro Địa chất (Chi phí móng cọc)
def create_geological_risk(row):
    """Giả định: Đất yếu (phù sa, sét) có rủi ro chi phí móng cao."""
    risk_factor = 1.0
    if row['Loai_dat'] in ['Đất phù sa', 'Đất sét']:
        risk_factor = 1.25  # Rủi ro cao: +25% chi phí móng/m2
    elif row['Loai_dat'] == 'Đá':
        risk_factor = 0.8  # Rủi ro thấp: -20% chi phí móng/m2

    # Chỉ số: Mức rủi ro * (Chi phí/m2)
    return risk_factor * row['Ty_le_kinh_phi_tren_DT']


df_featured['Rui_ro_Dia_chat_Moc'] = df_featured.apply(create_geological_risk, axis=1)

# Tính năng Rủi ro Tỷ giá/Vật tư Nhập khẩu
# Dự án càng lớn và chất lượng vật liệu càng cao thì càng nhạy cảm với tỷ giá.
df_featured['Rui_ro_Ty_gia'] = df_featured['Kinh_phi_nha_thau'] * (df_featured['Chat_luong_VL'] / 5)

# 3. MÃ HÓA, CHUẨN HÓA VÀ CHIA TẬP DỮ LIỆU
categorical_cols = ['Loai_cong_trinh', 'Loai_dat', 'Chi_nhanh_thau']
df_processed = pd.get_dummies(df_featured, columns=categorical_cols, drop_first=True)

# Chuẩn bị X và Y (Log Transform cho Y)
cols_to_drop = [TARGET_VARIABLE, 'STT', 'Ten_du_an', 'Ngay_khoi_cong', 'Ngay_hoan_thanh', 'Dia_diem',
                'Chi_phi_tuan_thu_planned', 'Chi_phi_tuan_thu_PLANNED_GOC']
X = df_processed.drop(columns=cols_to_drop, errors='ignore').select_dtypes(include=np.number)
df_processed.loc[df_processed[TARGET_VARIABLE] <= 0, TARGET_VARIABLE] = df_processed[TARGET_VARIABLE].median()
y = np.log1p(df_processed[TARGET_VARIABLE])

# Chia tập và Tiêu chuẩn hóa
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
categorical_prefixes = [f'{col}_' for col in categorical_cols]
scaling_cols = [col for col in X.columns if not any(col.startswith(prefix) for prefix in categorical_prefixes)]

scaler = StandardScaler()
scaler.fit(X_train[scaling_cols])
X_train[scaling_cols] = scaler.transform(X_train[scaling_cols])
X_test[scaling_cols] = scaler.transform(X_test[scaling_cols])

# 4. HUẤN LUYỆN MÔ HÌNH XGBOOST
print("\n--- Huấn luyện Mô hình XGBoost (Tối ưu cho App, Rủi ro Enhanced)... ---")
xgb_model = xgb.XGBRegressor(max_depth=5, learning_rate=0.08, subsample=0.7, n_estimators=200,
                             objective='reg:squarederror', random_state=42, n_jobs=-1)
xgb_model.fit(X_train, y_train)


# 5. ĐÁNH GIÁ (Kiểm tra lại R2 cuối cùng)
def evaluate_model(model_trained, X_data, y_true):
    y_pred_log = model_trained.predict(X_data)
    y_true_original = np.expm1(y_true)
    y_pred_original = np.expm1(y_pred_log)
    r2 = r2_score(y_true_original, y_pred_original)
    mae = mean_absolute_error(y_true_original, y_pred_original)
    return r2, mae


xgb_r2_test, xgb_mae_test = evaluate_model(xgb_model, X_test, y_test)

print(f"\n--- Đánh giá Cuối cùng của Mô hình XGBoost Cải tiến Rủi ro ---")
print(f"R2 Score (Test): {xgb_r2_test:.4f}")
print(f"MAE (Test): {xgb_mae_test:.2f}")

# 6. LƯU MÔ HÌNH VÀ CÁC THÀNH PHẦN CẦN THIẾT
# Lưu mô hình XGBoost
joblib.dump(xgb_model, XGB_MODEL_FILE)
# Lưu scaler (để chuẩn hóa dữ liệu input mới)
joblib.dump(scaler, SCALER_FILE)
# Lưu danh sách cột (để đảm bảo dữ liệu input mới có thứ tự cột đúng)
joblib.dump(X.columns, FEATURES_FILE)

print("\n=========================================================")
print(f"✅ XONG! Mô hình XGBoost đã được lưu vào: '{XGB_MODEL_FILE}'")
print(f"✅ Scaler đã được lưu vào: '{SCALER_FILE}'")
print(f"✅ Danh sách Features đã được lưu vào: '{FEATURES_FILE}'")
print("Mô hình này đã tích hợp các chỉ số rủi ro quan trọng và sẵn sàng triển khai.")
print("=========================================================")