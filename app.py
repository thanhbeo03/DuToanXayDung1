import streamlit as st
import pandas as pd
import datetime
import joblib
import numpy as np

# --- CẤU HÌNH DỮ LIỆU CHUNG (PHẢI TRÙNG KHỚP VỚI MÔ HÌNH HUẤN LUYỆN) ---

# Giả định hệ số chuẩn hóa cho các biến chi phí
SCALE_FACTOR = 1_000_000
# Giả định các cột phân loại
CATEGORICAL_COLS = ['Loai_cong_trinh', 'Loai_dat', 'Chi_nhanh_thau']

# --- DỮ LIỆU MAPPING ĐỂ TẠO FEATURES INPUT ---
DATA_LOAI_HINH = {
    # Thêm các giá trị cần thiết cho Feature Engineering của XGBoost
    "Nhà phố Hiện đại (Tiết kiệm)": {"Loai_cong_trinh": "Nhà phố", "Thoi_gian_thiet_ke_planned": 50,
                                     "Thoi_gian_thi_cong_planned": 300},
    "Nhà phố Kết hợp Kinh doanh": {"Loai_cong_trinh": "Cửa hàng", "Thoi_gian_thiet_ke_planned": 70,
                                   "Thoi_gian_thi_cong_planned": 400},
    "Nhà phố Tân cổ điển": {"Loai_cong_trinh": "Nhà phố", "Thoi_gian_thiet_ke_planned": 60,
                            "Thoi_gian_thi_cong_planned": 350},
    "Biệt thự Phố (Mini Villa)": {"Loai_cong_trinh": "Biệt thự", "Thoi_gian_thiet_ke_planned": 90,
                                  "Thoi_gian_thi_cong_planned": 450},
    "Biệt thự Đơn lập (Hiện đại)": {"Loai_cong_trinh": "Biệt thự", "Thoi_gian_thiet_ke_planned": 110,
                                    "Thoi_gian_thi_cong_planned": 500},
    "Biệt thự Cổ điển / Dinh thự": {"Loai_cong_trinh": "Biệt thự", "Thoi_gian_thiet_ke_planned": 120,
                                    "Thoi_gian_thi_cong_planned": 600}
}
DATA_KHU_VUC_ML = {
    "Trung tâm đặc biệt (Q1, Q3)": {"Loai_dat_default": "Đất sét"},
    "Nội thành cao cấp (Q2, Q7, Phú Nhuận)": {"Loai_dat_default": "Đất cát"},
    "Khu đô thị mới (Thủ Đức, Q12, Gò Vấp)": {"Loai_dat_default": "Đất cát"},
    "Ngoại thành (Bình Chánh, Hóc Môn, Củ Chi)": {"Loai_dat_default": "Đất phù sa"},
    "Vùng ven biển (Cần Giờ, Vũng Tàu)": {"Loai_dat_default": "Đất phù sa"},
    "Tỉnh lân cận (Bình Dương, Đồng Nai)": {"Loai_dat_default": "Đất cát"}
}

# --- 1. CẤU HÌNH HỆ THỐNG & GIAO DIỆN ---
st.set_page_config(
    page_title="Dự Toán Xây Dựng 2026 (AI Pro)",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("  DỰ BÁO CHI PHÍ XÂY DỰNG: HYBRID ML-RULE")
today = datetime.date.today()
quarter = (today.month - 1) // 3 + 1
st.markdown(f"*Dữ liệu cập nhật: Q{quarter}/{today.year} | Mô hình: **XGBoost Rủi ro** + Rule-based 2026*")
st.markdown("---")


# --- TẢI MÔ HÌNH VÀ CÁC THÀNH PHẦN TIỀN XỬ LÝ (MỚI) ---
@st.cache_resource
def load_ml_assets():
    try:
        xgb_model = joblib.load('model_xgboost_app.pkl')
        scaler = joblib.load('scaler_app.pkl')
        feature_cols = joblib.load('features_app.pkl')
        return xgb_model, scaler, feature_cols
    except FileNotFoundError:
        st.error("LỖI: Không tìm thấy file mô hình (.pkl). Vui lòng chạy đoạn code huấn luyện trước.")
        return None, None, None
    except Exception as e:
        st.error(f"Lỗi khi tải mô hình: {e}")
        return None, None, None


xgb_model, scaler, feature_cols = load_ml_assets()
if xgb_model is None:
    st.stop()

# --- 2. DỮ LIỆU CỐT LÕI (CORE DATA 2026) - ĐÃ SỬA LỖI CẤU TRÚC DICTIONARY ---
# A. GIÁ CƠ SỞ 2026 (Rule-Based)
GIA_NHAN_CONG_BASE = 1_950_000  # VNĐ/m2
GIA_VAT_TU_THO_BASE = 2_750_000  # VNĐ/m2
# B. DATA MAPPING: KHU VỰC (Rule-Based)
DATA_KHU_VUC = {
    "Trung tâm đặc biệt (Q1, Q3)": {"hs_nc": 1.50, "hs_vc": 1.30, "desc": "Cấm tải ngày, thi công đêm. Giá cao nhất."},
    "Nội thành cao cấp (Q2, Q7, Phú Nhuận)": {"hs_nc": 1.20, "hs_vc": 1.10,
                                              "desc": "Yêu cầu kỹ thuật cao, an toàn lao động gắt gao."},
    "Khu đô thị mới (Thủ Đức, Q12, Gò Vấp)": {"hs_nc": 1.00, "hs_vc": 1.00,
                                              "desc": "Khu vực chuẩn (Baseline). Đường rộng, dễ thi công."},
    "Ngoại thành (Bình Chánh, Hóc Môn, Củ Chi)": {"hs_nc": 0.90, "hs_vc": 1.05,
                                                  "desc": "Nhân công rẻ, nhưng vận chuyển vật tư xa hơn."},
    "Vùng ven biển (Cần Giờ, Vũng Tàu)": {"hs_nc": 0.85, "hs_vc": 1.15,
                                          "desc": "Tốn phí vận chuyển & vật liệu chống ăn mòn."},
    "Tỉnh lân cận (Bình Dương, Đồng Nai)": {"hs_nc": 0.82, "hs_vc": 1.10, "desc": "Giá cạnh tranh nhất."}
}
# C. DATA MAPPING: LOẠI HÌNH & KIẾN TRÚC (Rule-Based)
DATA_LOAI_HINH_RB = {
    "Nhà phố Hiện đại (Tiết kiệm)": {"hs_kc": 1.0, "hs_ht": 1.0, "chat_luong_vl": 2},
    "Nhà phố Kết hợp Kinh doanh": {"hs_kc": 1.1, "hs_ht": 1.05, "chat_luong_vl": 3},
    "Nhà phố Tân cổ điển": {"hs_kc": 1.05, "hs_ht": 1.25, "chat_luong_vl": 4},
    "Biệt thự Phố (Mini Villa)": {"hs_kc": 1.25, "hs_ht": 1.25, "chat_luong_vl": 4},
    "Biệt thự Đơn lập (Hiện đại)": {"hs_kc": 1.35, "hs_ht": 1.30, "chat_luong_vl": 5},
    "Biệt thự Cổ điển / Dinh thự": {"hs_kc": 1.50, "hs_ht": 1.60, "chat_luong_vl": 5}
}
# D. GÓI VẬT TƯ HOÀN THIỆN (SỬA CẤU TRÚC LỖI TẠI ĐÂY)
DATA_GOI_VT = {
    "Gói Cơ bản (Nhà cho thuê)": {"Gia_Goi": 2_200_000, "Chat_luong_VL_ML": 2},
    "Gói Phổ thông (Ở tiêu chuẩn)": {"Gia_Goi": 3_200_000, "Chat_luong_VL_ML": 3},
    "Gói Khá (Căn hộ cao cấp)": {"Gia_Goi": 4_500_000, "Chat_luong_VL_ML": 4},
    "Gói Sang trọng (Biệt thự)": {"Gia_Goi": 7_000_000, "Chat_luong_VL_ML": 5},
    "Gói Luxury (Nhập khẩu)": {"Gia_Goi": 10_000_000, "Chat_luong_VL_ML": 5}
}

# --- 3. INPUT NGƯỜI DÙNG (SIDEBAR) ---
with st.sidebar:
    st.header("🛠️ THÔNG SỐ CÔNG TRÌNH")

    # 1. Chọn Vị trí
    khu_vuc = st.selectbox("Vị trí xây dựng", list(DATA_KHU_VUC.keys()), index=2)
    st.caption(f"ℹ️ {DATA_KHU_VUC[khu_vuc]['desc']}")

    # 2. Chọn Loại hình
    loai_hinh = st.selectbox("Loại hình kiến trúc", list(DATA_LOAI_HINH_RB.keys()))

    # 3. Diện tích
    dien_tich = st.number_input("Tổng diện tích sàn xây dựng (m2)", 50.0, 5000.0, 250.0)

    # 4. Hoàn thiện (Dùng để tính giá thầu cơ sở & map Chat_luong_VL cho ML)
    goi_vt = st.selectbox("Gói vật tư hoàn thiện", list(DATA_GOI_VT.keys()), index=1)

    # SỬA LỖI DÒNG 124: Truy cập key 'Chat_luong_VL_ML' từ từ điển con
    chat_luong_vl_ml = DATA_GOI_VT[goi_vt]['Chat_luong_VL_ML']

    st.markdown("---")
    st.subheader("🔥 THÔNG SỐ RỦI RO (Cho Mô hình ML)")

    # 5. Kinh phí thầu gốc (INPUT cho ML - Đã chuẩn hóa đơn vị)
    # Rất quan trọng: Nhập theo đơn vị Triệu VNĐ
    kinh_phi_thau_scaled = st.number_input(
        "Kinh phí Thầu GỐC (Đơn vị: Triệu VNĐ)",
        100.0, 10000.0, 1500.0,  # Giả sử 1.5 tỷ = 1500 (Triệu)
        help="Nhập giá trị đã chia cho 1,000,000 (Ví dụ: 1.5 tỷ VNĐ -> Nhập 1500)"
    )

    # 6. Thời gian thực tế (Tính rủi ro trượt tiến độ)
    default_thoi_gian = DATA_LOAI_HINH[loai_hinh]['Thoi_gian_thi_cong_planned']
    thoi_gian_thuc_te = st.number_input("Thời gian THỰC TẾ thi công (ngày)", 100, 1000, default_thoi_gian)

    # 7. Loại đất (Tính rủi ro Địa chất)
    default_loai_dat = DATA_KHU_VUC_ML[khu_vuc]['Loai_dat_default']
    loai_dat_input = st.selectbox("Loại đất thực tế khảo sát", ['Đất cát', 'Đất phù sa', 'Đất sét', 'Đá'],
                                  index=['Đất cát', 'Đất phù sa', 'Đất sét', 'Đá'].index(default_loai_dat))

    st.markdown("---")
    st.subheader("⚙️ YẾU TỐ RULE-BASED (2026)")
    is_pccc = st.checkbox("Yêu cầu PCCC (Kinh doanh/Cao tầng)", value=("Kinh doanh" in loai_hinh))
    is_cat_hiem = st.checkbox("Tính trượt giá Vật liệu (Cát/Đá)", value=True)
    is_ven_bien = ("biển" in khu_vuc.lower() or "Vũng Tàu" in khu_vuc or "Cần Giờ" in khu_vuc)
    if is_ven_bien:
        st.warning("🌊 Đã kích hoạt chế độ: Chống ăn mòn muối biển.")

# --- 4. ENGINE TÍNH TOÁN (HYBRID LOGIC) ---
if st.button("🚀 DỰ TOÁN CHI PHÍ TỔNG HỢP", type="primary", use_container_width=True):

    # ----------------------------------------------------
    # PHẦN 1: TÍNH TOÁN GIÁ THẦU CƠ SỞ (RULE-BASED)
    # ----------------------------------------------------
    kv = DATA_KHU_VUC[khu_vuc]
    lh_rb = DATA_LOAI_HINH_RB[loai_hinh]

    # A. Nhân công
    nc_final = GIA_NHAN_CONG_BASE * kv['hs_nc'] * lh_rb['hs_ht']
    total_nc = nc_final * dien_tich
    # B. Vật tư Thô
    vt_tho_final = GIA_VAT_TU_THO_BASE * kv['hs_vc'] * lh_rb['hs_kc']
    if is_ven_bien: vt_tho_final *= 1.12
    if is_cat_hiem: vt_tho_final *= 1.05
    total_vt_tho = vt_tho_final * dien_tich
    # C. Vật tư Hoàn thiện
    hao_hut = 1.05 if "Biệt thự" in loai_hinh else 1.0
    # SỬA LỖI DÒNG NÀY: Truy cập Gia_Goi
    vt_ht_final = DATA_GOI_VT[goi_vt]['Gia_Goi'] * hao_hut * (1 + (kv['hs_vc'] - 1) * 0.5)
    total_vt_ht = vt_ht_final * dien_tich
    # D. Phụ phí 2026
    phi_pccc = 450_000 * dien_tich if is_pccc else 0

    # TỔNG CỘNG RULE-BASED
    tong_cong_rb = total_nc + total_vt_tho + total_vt_ht + phi_pccc
    don_gia_m2_rb = tong_cong_rb / dien_tich
    gia_khoan_tho_rb = (total_nc + total_vt_tho) / dien_tich

    # ----------------------------------------------------
    # PHẦN 2: DỰ ĐOÁN CHI PHÍ CUỐI CÙNG (ML-POWERED)
    # ----------------------------------------------------

    # 1. Chuẩn bị DataFrame cho ML
    lh_ml = DATA_LOAI_HINH[loai_hinh]

    data = {
        'Dien_tich': dien_tich,
        'Kinh_phi_nha_thau': kinh_phi_thau_scaled,  # Đã chuẩn hóa
        'Chat_luong_VL': chat_luong_vl_ml,
        'Thoi_gian_thuc_te': thoi_gian_thuc_te,
        'Thoi_gian_thiet_ke_planned': lh_ml['Thoi_gian_thiet_ke_planned'],
        'Thoi_gian_thi_cong_planned': lh_ml['Thoi_gian_thi_cong_planned'],
        'Loai_cong_trinh': lh_ml['Loai_cong_trinh'],
        'Loai_dat': loai_dat_input,
        'Chi_nhanh_thau': 1
    }
    input_df = pd.DataFrame([data])

    # 2. TẠO CÁC TÍNH NĂNG RỦI RO (Feature Engineering)
    input_df['Ty_le_kinh_phi_tren_DT'] = input_df['Kinh_phi_nha_thau'] / input_df['Dien_tich'].replace(0, 1)
    input_df['Chenh_lech_TG'] = input_df['Thoi_gian_thuc_te'] - input_df['Thoi_gian_thi_cong_planned']
    input_df['Tong_TG_Ke_hoach'] = input_df['Thoi_gian_thiet_ke_planned'] + input_df['Thoi_gian_thi_cong_planned']
    input_df['Rui_ro_Bien_dong'] = input_df['Kinh_phi_nha_thau'] * np.sqrt(input_df['Thoi_gian_thuc_te']) / 1000
    input_df['Bat_on_Ke_hoach_Ty_le'] = input_df['Chenh_lech_TG'] / input_df['Tong_TG_Ke_hoach'].replace(0, 1)
    input_df['Chat_luong_Kinh_phi_Tuong_tac'] = input_df['Chat_luong_VL'] * input_df['Kinh_phi_nha_thau']


    # Rủi ro Địa chất
    def create_geological_risk_predict(row):
        risk_factor = 1.0
        if row['Loai_dat'] in ['Đất phù sa', 'Đất sét']:
            risk_factor = 1.25
        elif row['Loai_dat'] == 'Đá':
            risk_factor = 0.8
        return risk_factor * row['Ty_le_kinh_phi_tren_DT']


    input_df['Rui_ro_Dia_chat_Moc'] = input_df.apply(create_geological_risk_predict, axis=1)
    # Rủi ro Tỷ giá/Vật tư Nhập khẩu
    input_df['Rui_ro_Ty_gia'] = input_df['Kinh_phi_nha_thau'] * (input_df['Chat_luong_VL'] / 5)

    # 3. Mã hóa & Chuẩn hóa (Giống hệt lúc huấn luyện)
    input_processed = pd.get_dummies(input_df, columns=CATEGORICAL_COLS, drop_first=True)
    final_input = pd.DataFrame(0, index=[0], columns=feature_cols)
    for col in input_processed.columns:
        if col in final_input.columns:
            final_input[col] = input_processed[col].values

    scaling_cols_predict = [col for col in final_input.columns if
                            not any(col.startswith(f'{c}_') for c in CATEGORICAL_COLS)]
    final_input[scaling_cols_predict] = scaler.transform(final_input[scaling_cols_predict])

    # 4. DỰ ĐOÁN & CHUYỂN NGƯỢC ĐƠN VỊ
    y_pred_log = xgb_model.predict(final_input)
    final_cost_prediction_scaled = np.expm1(y_pred_log)[0]
    final_cost_prediction_ml = final_cost_prediction_scaled * SCALE_FACTOR  # Kết quả cuối cùng

    # ----------------------------------------------------
    # PHẦN 3: HIỂN THỊ KẾT QUẢ TỔNG HỢP
    # ----------------------------------------------------

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("💰 BẢNG DỰ TOÁN CHI TIẾT (RULE-BASED)")
        # Thẻ hiển thị tổng tiền Rule-Based
        st.info(f"GIÁ THẦU CƠ SỞ (Rule-Based): **{tong_cong_rb:,.0f} VNĐ**")

        df_details = pd.DataFrame([
            {"Hạng mục": "1. Nhân công & Giám sát", "Giá trị": total_nc, "Ghi chú": f"Đơn giá: {nc_final:,.0f}/m2"},
            {"Hạng mục": "2. Vật tư Phần Thô (Cát/Đá/Sắt)", "Giá trị": total_vt_tho,
             "Ghi chú": f"Đơn giá: {vt_tho_final:,.0f}/m2"},
            {"Hạng mục": "3. Vật tư Hoàn Thiện", "Giá trị": total_vt_ht, "Ghi chú": f"Gói: {goi_vt}"},
            {"Hạng mục": "4. Chi phí PCCC (Luật 2026)", "Giá trị": phi_pccc, "Ghi chú": "Cửa chống cháy, vách ngăn..."},
        ])
        st.dataframe(df_details.style.format({"Giá trị": "{:,.0f}"}), use_container_width=True)

        st.subheader("📊 DỰ BÁO CHI PHÍ SAU RỦI RO (ML-Powered)")
        # Thẻ hiển thị tổng tiền ML
        delta_cost_ml = final_cost_prediction_ml - tong_cong_rb
        st.success(f"CHI PHÍ TUÂN THỦ CUỐI CÙNG (AI): **{final_cost_prediction_ml:,.0f} VNĐ**")

        df_comparison = pd.DataFrame({
            "Chỉ số": ["Giá Thầu Cơ sở (Rule)", "Dự báo Cuối cùng (AI)", "Chênh lệch Rủi ro Dự báo"],
            "Giá trị": [tong_cong_rb, final_cost_prediction_ml, delta_cost_ml]
        })
        st.dataframe(df_comparison.style.format({"Giá trị": "{:,.0f}"}), use_container_width=True)

    with col2:
        st.subheader("📊 CHỈ SỐ TỔNG HỢP")

        st.metric("Đơn giá Trọn gói CƠ SỞ / m2", f"{don_gia_m2_rb:,.0f}", delta="Rule-Based")
        st.metric("Đơn giá Trọn gói AI / m2", f"{final_cost_prediction_ml / dien_tich:,.0f}", delta="ML-Powered")

        st.markdown("---")

        # Metric Độ lệch
        delta_percent = (delta_cost_ml / tong_cong_rb) * 100 if tong_cong_rb != 0 else 0
        st.metric("Tỷ lệ Phát sinh Dự báo (Rủi ro)", f"{delta_percent:,.2f} %", delta=f"{delta_cost_ml:,.0f} VNĐ",
                  delta_color="inverse")

        st.markdown("---")
        st.caption("⚠️ **Phân tích Rủi ro:**")
        if loai_dat_input in ['Đất phù sa', 'Đất sét']:
            st.error(f"RỦI RO MÓNG CAO: Loại đất **{loai_dat_input}** đã làm tăng dự báo phát sinh chi phí.")
        if chat_luong_vl_ml >= 4:
            st.warning("CẢNH BÁO: VL cao cấp có rủi ro lớn về biến động Tỷ giá.")
        if thoi_gian_thuc_te > default_thoi_gian * 1.1:  # Nếu trễ hơn 10%
            st.error(f"Dự án trễ **{thoi_gian_thuc_te - default_thoi_gian} ngày** có thể làm tăng chi phí quản lý.")

    # --- 6. LỜI KHUYÊN EXPERT ---
    st.divider()
    st.markdown(f"""
    ### 💡 NHẬN ĐỊNH TỔNG HỢP CỦA CHUYÊN GIA (HYBRID MODEL)
    1. **Giá Thầu Cơ sở ({tong_cong_rb:,.0f} VNĐ)** là mức giá tốt nhất nếu không có rủi ro.
    2. **Chi phí Tuân thủ Cuối cùng ({final_cost_prediction_ml:,.0f} VNĐ)** là mức chi phí dự kiến thực tế sau khi tính đến các rủi ro: **Địa chất ({loai_dat_input})**, **Trượt tiến độ ({thoi_gian_thuc_te} ngày)**, và **Biến động vật tư cao cấp**.
    3. **Khoản Chênh lệch ({delta_cost_ml:,.0f} VNĐ)** cần được Chủ đầu tư dự trù, vì đây là khoản chi phí tiềm năng phát sinh ngoài tầm kiểm soát của dự toán truyền thống.
    """)