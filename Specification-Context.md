
# Dự báo Chất lượng Không khí & Phân tích Môi trường (Beijing Multi-Site Air Quality)

## 0. CHỈ DẪN HỆ THỐNG (SYSTEM INSTRUCTIONS)

1. **Khóa hạt giống ngẫu nhiên toàn cục:** `RANDOM_SEED = 42` bắt buộc cho `random`, `numpy`, `scikit-learn`, `xgboost`.
2. **Không xáo trộn chuỗi thời gian:** Tuyệt đối không dùng `train_test_split(..., shuffle=True)`. Bắt buộc chia tuần tự theo mốc thời gian ở Mục 4.
3. **Chống rò rỉ dữ liệu tuyệt đối (Zero Data Leakage):** Mọi bộ biến đổi (`RobustScaler`, bảng trung bình lịch sử để điền khoảng trống lớn, giá trị lag/rolling) **chỉ được `fit` trên tập Train**, sau đó mới `transform` cho Validation, Test, Spatial Holdout và dữ liệu mới.
4. **Chống rò rỉ cùng thời điểm:** Khi dự báo `PM2.5` tại mốc $t + h$ ($h \in \{1, \dots, 24\}$), chỉ dùng thông tin của các chất ô nhiễm khác (`PM10`, `SO2`, `NO2`, `CO`, `O3`) ở thời điểm $\le t$.
5. **Không xóa ngoại lai ô nhiễm:** Các đỉnh `PM2.5 > 150 µg/m³` (lên tới `999 µg/m³`) là sự kiện khói mù thực tế cần cảnh báo — **không xóa, không clip**.
6. **Đúng phạm vi đề tài (4 mô hình, 5 thước đo, 6 chức năng):**
   - Mô hình: **Multiple Regression (Ridge)** *(Baseline)* + **SARIMAX**, **Random Forest**, **XGBoost** *(3 mô hình chính)* + **Persistence** *(mốc đối chứng vật lý)*.
   - Đánh giá: **MAE**, **RMSE**, **Spatial Holdout Error** *(bắt buộc)* + **MAPE**, **$R^2$** *(bổ trợ)*.
   - Sản phẩm: Gói tái sử dụng `air_quality_pipeline_v1.joblib`, biểu đồ báo cáo 300 dpi, và ứng dụng **Streamlit Dashboard 6 chức năng** có **cảnh báo ngưỡng**.
7. **Khả năng tái sử dụng đa bộ dữ liệu:** Mọi hàm tiền xử lý và dự báo phải nhận **Schema đầu vào chuẩn hóa** (Mục 2.2) để có thể áp dụng trực tiếp cho bộ dữ liệu quan trắc không khí khác ngoài Bắc Kinh.
8. **Cập nhật Khóa Kết Quả:** Sau khi chạy thực nghiệm hoàn chỉnh, cập nhật số liệu thực tế và mã `SHA-256` vào **Mục 10** để file này trở thành bản lưu trữ kết quả duy nhất.
9. **Chỉ đánh giá trên giá trị quan sát thật:** Mọi chỉ số (MAE, RMSE, MAPE, R², Precision/Recall/F1)
   chỉ tính trên các dòng mà PM2.5(t+h) là giá trị gốc, KHÔNG phải giá trị đã điền khuyết.
   Giữ cột cờ `is_imputed_<biến>` cho mọi biến được điền.

---

## 1. TỔNG QUAN ĐỀ TÀI & CƠ SỞ KHOA HỌC

### 1.1. Thông tin đề tài
- **Tên đề tài:** Dự báo chất lượng không khí ($\text{PM}_{2.5}$) và phân tích môi trường đa trạm (Environmental Analytics / Smart City).
- **Biến mục tiêu:** Nồng độ bụi mịn `PM2.5` ($\mu\text{g/m}^3$).
- **Tầm dự báo (Forecast Horizon):** Hỗ trợ dự báo đa bước ngắn hạn **1 đến 24 giờ tới** ($h \in \{1, \dots, 24\}$; báo cáo chuẩn tại $h = 1\text{h}, 6\text{h}, 12\text{h}, 24\text{h}$; Dashboard hiển thị đường dự báo 24 giờ liên tục).

### 1.2. Hai bài báo nền tảng & Điểm cải tiến cốt lõi
1. **Tsokov et al. (Sustainability, 2022):** *A Hybrid Spatiotemporal Deep Model Based on CNN and LSTM for Air Pollution Prediction* ([MDPI 2071-1050/14/9/5104](https://www.mdpi.com/2071-1050/14/9/5104), file cục bộ: `sustainability-14-05104-v2.pdf`).
   - **Kế thừa:** Chiến lược điền khuyết lai theo ngưỡng khoảng trống `20 giờ`, chuẩn hóa `RobustScaler` chống méo thang đo do đỉnh ô nhiễm, phân chia tuần tự Train / Val / Test theo mốc thời gian.
   - **Khắc phục:** Thay thế kiến trúc Deep Learning (CNN-LSTM + GA) nặng nề, khó giải thích ("hộp đen") bằng hệ thống mô hình gọn nhẹ, minh bạch gồm **Multiple Regression**, **SARIMAX**, **Random Forest**, **XGBoost**.
2. **Wu & Qu (Environmental Monitoring and Assessment, 2026):** *Interpretable short-term PM2.5 forecasting using meteorology–pollution coupling across multiple Beijing monitoring stations* ([Springer 10.1007/s10661-026-15799-9](https://link.springer.com/article/10.1007/s10661-026-15799-9)).
   - **Áp dụng:** Khung đánh giá chống rò rỉ dữ liệu trên đủ 12 trạm, thiết kế đặc trưng **khớp nối khí tượng – ô nhiễm**, kiểm định chuyển giao sang trạm chưa từng thấy (**Spatial Holdout Error**), và giải thích đóng góp thuận/nghịch của từng biến bằng **SHAP**.

## 2. DỮ LIỆU, SCHEMA CHUẨN HÓA & KẾT QUẢ EDA ĐÃ KIỂM CHỨNG

### 2.1. Bộ dữ liệu gốc của dự án
- **Nguồn:** Beijing Multi-Site Air-Quality Data Set ([UCI ML Repository #501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)).
- **Quy mô:** 12 trạm quan trắc × 35.064 giờ (`2013-03-01 00:00` – `2017-02-28 23:00`) = **420.768 bản ghi**.

### 2.2. Chuẩn hóa Schema đầu vào (Portable Input Schema)
Mọi bộ dữ liệu (kể cả khi người dùng khác áp dụng pipeline cho thành phố/tập dữ liệu khác) **bắt buộc chuẩn hóa** về các cột sau trước khi đưa vào pipeline:
| Nhóm | Tên cột chuẩn | Kiểu dữ liệu / Đơn vị | Ghi chú |
| :--- | :--- | :--- | :--- |
| Thời gian | `datetime` | `datetime64[ns]` (`YYYY-MM-DD HH:MM:SS`) | Sắp xếp tăng dần theo từng trạm |
| Không gian | `station`, `latitude`, `longitude`, `zone` | `str`, `float`, `float`, `str` | `zone` $\in$ `{Urban, Suburban, Rural}` (từ `stations.json`) |
| Mục tiêu | `PM2.5` | `float` ($\mu\text{g/m}^3$) | Biến mục tiêu dự báo |
| Ô nhiễm khác | `PM10`, `SO2`, `NO2`, `CO`, `O3` | `float` | Chỉ dùng dạng `lag`/quá khứ khi dự báo |
| Khí tượng | `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `wd` | `float`, `str` (16 hướng hoặc độ $0^\circ\text{–}360^\circ$) | Biến ngoại sinh khí tượng |

### 2.3. Danh sách 12 trạm Bắc Kinh (`data/stations.json`)
| Trạm | `lat` | `lon` | `zone` | `district` | Vai trò trong thực nghiệm |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Aotizhongxin` | 39.982 | 116.397 | Urban | Chaoyang | Train / Val / Test |
| `Dongsi` | 39.929 | 116.417 | Urban | Dongcheng | Train / Val / Test *(ô nhiễm cao nhất — trạm đại diện SARIMAX Urban)* |
| `Guanyuan` | 39.929 | 116.339 | Urban | Xicheng | Train / Val / Test |
| `Gucheng` | 39.914 | 116.184 | Urban | Shijingshan | **Spatial Holdout (Urban)** |
| `Nongzhanguan` | 39.937 | 116.461 | Urban | Chaoyang | Train / Val / Test |
| `Tiantan` | 39.886 | 116.407 | Urban | Dongcheng | Train / Val / Test |
| `Wanliu` | 39.987 | 116.287 | Urban | Haidian | Train / Val / Test |
| `Wanshouxigong` | 39.878 | 116.352 | Urban | Xicheng | Train / Val / Test |
| `Changping` | 40.217 | 116.230 | Suburban | Changping | Train / Val / Test |
| `Huairou` | 40.328 | 116.628 | Suburban | Huairou | Train / Val / Test |
| `Shunyi` | 40.127 | 116.655 | Suburban | Shunyi | Train / Val / Test |
| `Dingling` | 40.292 | 116.220 | Rural | Changping | **Spatial Holdout (Rural)** *(trạm đại diện nền Rural)* |

### 2.4. Kết quả EDA đã kiểm chứng (Ground Truth từ `docs/eda_notes.md`)
- **Dữ liệu thiếu:** `CO` (4.92%), `O3` (3.16%), `NO2` (2.88%), `SO2` (2.14%), `PM2.5` (**2.08%**), `PM10` (1.53%); khí tượng gần như đầy đủ (`wd` 0.43%, `DEWP` 0.10%, `TEMP`/`PRES` 0.09%, `RAIN`/`WSPM` < 0.1%). Thiếu nhiều nhất: `Shunyi` (2.03%), `Dongsi` (1.81% — `CO` thiếu 9.1%), `Huairou` (1.78%). Có đoạn khuyết kéo dài > 1.000 giờ liên tục.
- **Phân phối `PM2.5`:** Lệch phải mạnh (`Skewness = 2.01`), cực đại **999.0 µg/m³** (`Wanshouxigong`), **957.0 µg/m³** (`Wanliu`).
- **Phân hóa không gian (`Urban > Suburban > Rural`):** Dẫn đầu là `Dongsi` (mean 86.19; median 61.0; p95 260.0; **16.94%** giờ > 150 µg/m³), `Wanshouxigong` (85.02; 16.31% > 150), `Nongzhanguan` (84.84; 16.55% > 150); thấp nhất là `Dingling` (Rural).
- **Tính mùa vụ & theo giờ:** Nặng nhất vào Thu – Đông (tháng 10–3, đỉnh tháng 12 lúc 20h–23h đạt **126–131 µg/m³**); thấp nhất vào mùa hè (tháng 7–8, 14h–17h khoảng **49–50 µg/m³**).
- **Tương quan Pearson với `PM2.5`:** `PM10` ($r = 0.884$), `CO` ($r = 0.790$), `NO2` ($r = 0.667$), `SO2` ($r = 0.482$); khí tượng: `WSPM` ($r = -0.272$), `O3` ($r = -0.150$), `TEMP` ($r = -0.131$), `DEWP` ($r = +0.115$), `PRES` ($r = +0.019$), `RAIN` ($r = -0.014$).
- **Hướng gió (`wd`):** Cao nhất tại `ESE` (**102.01 µg/m³**), `E` (**101.71 µg/m³**), `ENE` (**97.83 µg/m³**); thấp nhất (làm sạch không khí) tại nhóm Tây Bắc `NW` (~51 µg/m³), `NNW`, `WNW` (< 60 µg/m³).

---

## 3. PIPELINE XỬ LÝ DỮ LIỆU & PHÂN NHÁNH ĐẶC TRƯNG

### Bước 3.1: Làm sạch & Điền khuyết lai (Hybrid Imputation — Chống rò rỉ)
Thực hiện độc lập trong từng trạm sau khi đảm bảo trục thời gian liên tục theo tần suất cố định (`1h` cho dữ liệu theo giờ):
- **Ngưỡng khoảng trống:** `GAP_THRESHOLD = 20` giờ (kế thừa Tsokov et al., 2022).
- **Biến số liên tục** (`PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`, `TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`):
  1. **Khoảng trống ngắn (`gap_len <= 20`):** Nội suy tuyến tính (`interpolate(method='time', limit=20)`).
  2. **Khoảng trống dài (`gap_len > 20`):** Trung bình giữa giá trị hợp lệ liền trước ($v_{\text{prev}}$) và trung bình lịch sử cùng `(month, day, hour)` của các năm khác **chỉ tính trên tập Train** ($\bar{v}_{\text{hist}}$):
     $$v_{\text{fill}}(t) = \frac{v_{\text{prev}} + \bar{v}_{\text{hist}}(\text{month}, \text{day}, \text{hour})}{2}$$
     *(Fallback: trung bình `(month, hour)` trên tập Train; nếu khuyết ở đầu chuỗi thì `bfill` trong tập Train).*
- **Hướng gió (`wd`):** `ffill` (sau đó `bfill` nếu thiếu dòng đầu) trong từng trạm, quy đổi 16 hướng sang góc $\theta \in [0^\circ, 360^\circ)$:
  ```python
  WD_TO_DEG = {
      "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
      "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
      "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
      "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5,
  }
  ```
- **Chuẩn hóa:** Dùng `RobustScaler()` (`(x - Q2) / (Q3 - Q1)`) **chỉ `fit` trên tập Train**. Giữ nguyên biến mục tiêu `PM2.5` ở đơn vị gốc $\mu\text{g/m}^3$ (hoặc `inverse_transform` trước khi tính sai số) để mọi mô hình so sánh trên cùng đơn vị.
- **Cờ điền khuyết:** Tạo `is_imputed_PM2.5` (và cờ cho các biến khác) trước khi điền.
- **Lưu ý:** Nội suy tuyến tính dùng giá trị sau khoảng trống nên đặc trưng tại t có thể "thấy" tương lai.
  Bản chính: giữ nội suy như Tsokov, đánh giá chỉ trên mục tiêu quan sát thật.
  Bản thử nghiệm (ablation): điền nhân quả (ffill, giới hạn 20h) cho Val/Test và báo cáo chênh lệch MAE.

### Bước 3.2: Phân nhánh Đặc trưng (Feature Engineering)
Đặt biến mục tiêu dự báo tại tầm $h \in \{1, \dots, 24\}$ là $y_h(t) = \text{PM2.5}(t + h)$. Mọi đặc trưng chỉ sử dụng thông tin tại thời điểm $\le t$:

- **Nhánh A — Dữ liệu cho SARIMAX:**
  - Kiểm định tính dừng chuỗi `PM2.5` trên tập Train bằng **ADF (Augmented Dickey-Fuller test)** để xác định bậc sai phân $d$.
  - Chuỗi nội sinh: $y_t = \text{PM2.5}(t)$.
  - Ma trận biến ngoại sinh khí tượng $X_t$ (đã `RobustScaler`): `DEWP`, `PRES`, `RAIN`, `WSPM`, `u_wind`, `v_wind` (kiểm tra VIF để xử lý đa cộng tuyến với `TEMP`).

- **Nhánh B — Dữ liệu cho Multiple Regression, Random Forest & XGBoost:**
  1. **Khí tượng & Vector gió tại $t$:** `DEWP`, `PRES`, `RAIN`, `WSPM`, `wd_sin`, `wd_cos`, `u_wind = -WSPM * sin(wd_rad)`, `v_wind = -WSPM * cos(wd_rad)`.
  2. **Khớp nối khí tượng – ô nhiễm (Coupling):** `temp_dewp_spread = TEMP - DEWP`, `pm25_x_wspm = PM2.5(t) * WSPM(t)`.
  3. **Biến trễ ô nhiễm (Lags — tại $\le t$):**
     - `PM2.5`: `lag_0` (tại $t$), `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`, `lag_24`.
     - `PM10`, `SO2`, `NO2`, `CO`, `O3`: `lag_0`, `lag_1`, `lag_6`, `lag_24`.
     - Sai phân tốc độ biến thiên: `pm25_diff_1 = PM2.5(t) - PM2.5(t-1)`, `pm25_diff_3 = PM2.5(t) - PM2.5(t-3)`.
  4. **Thống kê trượt quá khứ (Rolling windows trên $[t-w+1, t]$):**
     - `pm25_roll_mean_3`, `pm25_roll_std_3`
     - `pm25_roll_mean_6`, `pm25_roll_std_6`
     - `pm25_roll_mean_24`, `pm25_roll_std_24`, `pm25_roll_max_24`
     - `wspm_roll_mean_6`, `dewp_roll_mean_6`
  5. **Thời gian tuần hoàn:** `hour_sin`, `hour_cos`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `is_heating_season` (`month in [11, 12, 1, 2, 3]`).
  6. **Metadata không gian:** `latitude`, `longitude`, `zone_encoded` (`Rural=0`, `Suburban=1`, `Urban=2`). *(Không dùng One-Hot tên trạm khi chạy Spatial Holdout để mô hình tổng quát hóa được sang trạm mới).*

---

## 4. PHÂN CHIA DỮ LIỆU (TEMPORAL SPLIT + SPATIAL HOLDOUT)

### 4.1. Chia tuần tự theo thời gian (3 tập — không xáo trộn)
| Tập dữ liệu | Khoảng thời gian (Beijing 2013–2017) | Tỷ lệ | Mục đích |
| :--- | :--- | :---: | :--- |
| **Train** | `2013-03-01 00:00` – `2016-02-29 23:00` | ~75.0% (3 năm) | Huấn luyện mô hình, fit `RobustScaler`, tính bảng điền khuyết lịch sử |
| **Validation** | `2016-03-01 00:00` – `2016-08-31 23:00` | ~12.5% (6 tháng) | Tinh chỉnh siêu tham số, chọn đặc trưng, early stopping cho XGBoost |
| **Test** | `2016-09-01 00:00` – `2017-02-28 23:00` | ~12.5% (6 tháng) | Đánh giá độc lập cuối cùng |

*(Lưu ý khi áp dụng cho bộ dữ liệu khác có chiều dài khác: giữ nguyên tỷ lệ tuần tự `75% Train / 12.5% Val / 12.5% Test` theo trục thời gian, không xáo trộn).*

### 4.2. Kiểm định chuyển giao không gian (Spatial Holdout Error)
- **2 trạm Holdout cố định:** `Gucheng` (Urban) và `Dingling` (Rural).
- **Quy trình:** Huấn luyện mô hình toàn cục trên **10 trạm còn lại** trong giai đoạn Train, sau đó dự báo và tính `MAE`, `RMSE` trên `Gucheng` và `Dingling` trong giai đoạn Test.

---

## 5. KIẾN TRÚC MÔ HÌNH & THƯỚC ĐO ĐÁNH GIÁ

### 5.1. Danh sách mô hình & Siêu tham số khóa (`RANDOM_SEED = 42`)
| Mô hình | Vai trò | Cấu hình khóa chuẩn |
| :--- | :--- | :--- |
| **Persistence (Naive)** | Đối chứng vật lý | $\hat{y}_h(t) = \text{PM2.5}(t)$ |
| **Multiple Regression (Ridge)** | **Baseline bắt buộc** | `Ridge(alpha=1.0, random_state=42)` trên đặc trưng đã `RobustScaler` |
| **SARIMAX** | **Mô hình thống kê chuỗi thời gian** | Chạy trên trạm đại diện (`Dongsi`, `Dingling`) với biến ngoại sinh khí tượng; bậc $d$ từ ADF test, cấu hình chuẩn `order=(1, d, 1)`, `seasonal_order=(1, 0, 1, 24)` — trích xuất hệ số $\beta$ khí tượng |
| **Random Forest** | **Mô hình cây (Bagging)** | `RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_split=5, max_features='sqrt', random_state=42, n_jobs=-1)` |
| **XGBoost** | **Mô hình cây (Boosting)** | `XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, tree_method='hist', random_state=42, n_jobs=-1, early_stopping_rounds=30)` |

- SARIMAX là mô hình cục bộ (fit riêng từng trạm), KHÔNG tham gia Spatial Holdout.
- Bảng so sánh riêng: tất cả mô hình (Persistence, Ridge, SARIMAX, RF, XGBoost)
  đánh giá trên đúng 2 trạm Dongsi và Dingling, cùng giai đoạn Test.
- Bảng toàn hệ thống (12 trạm) chỉ gồm Persistence, Ridge, RF, XGBoost.
### 5.2. Bộ thước đo đánh giá thống nhất (đơn vị gốc $\mu\text{g/m}^3$)
1. **MAE** (bắt buộc): $\frac{1}{N}\sum |y_i - \hat{y}_i|$
2. **RMSE** (bắt buộc): $\sqrt{\frac{1}{N}\sum (y_i - \hat{y}_i)^2}$ (nhạy với đỉnh ô nhiễm)
3. **Spatial Holdout Error** (bắt buộc): `MAE` & `RMSE` trên 2 trạm chưa thấy (`Gucheng`, `Dingling`)
4. **MAPE** (bổ trợ): $\frac{100\%}{N}\sum \left|\frac{y_i - \hat{y}_i}{\max(y_i, 1.0)}\right|$ *(dùng $\max(y_i, 1.0)$ để tránh chia cho 0)*
5. **$R^2$ Score** (bổ trợ): $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$
6. **Cảnh báo ngưỡng > 150 µg/m³:** Precision, Recall, F1-Score.

---

## 6. CẤU TRÚC FILE ĐÓNG GÓI KẾT QUẢ DUY NHẤT (PORTABLE ARTIFACT)

- Kiểm tra dung lượng sau khi huấn luyện; mục tiêu ≤ 500 MB.
- Lưu bằng joblib.dump(artifact, path, compress=3).
- Nếu vượt: giảm Random Forest (ví dụ n_estimators=100, max_depth=12, min_samples_leaf=5),
  chọn lại trên Validation và cập nhật Mục 5.1 cùng Mục 10.
Sau khi huấn luyện xong, hệ thống **BẮT BUỘC** xuất toàn bộ quy trình, mô hình và kết quả vào 1 file duy nhất `models/air_quality_pipeline_v1.joblib` kèm bản tóm tắt đọc được `models/experiment_summary.json` để người khác chỉ cần load lên là tái lập được kết quả hoặc gọi `predict()` / `retrain()` trên tập dữ liệu mới:

```python
artifact = {
    "metadata": {
        "project": "Air Quality Forecasting & Environmental Analytics",
        "version": "1.0.0",
        "target_col": "PM2.5",
        "horizons": [1, 6, 12, 24],
        "random_seed": 42,
        "gap_threshold_hours": 20,
        "temporal_split": {
            "train": ["2013-03-01 00:00:00", "2016-02-29 23:00:00"],
            "val":   ["2016-03-01 00:00:00", "2016-08-31 23:00:00"],
            "test":  ["2016-09-01 00:00:00", "2017-02-28 23:00:00"],
        },
        "spatial_holdout_stations": ["Gucheng", "Dingling"],
        "best_model_by_horizon": {1: "XGBoost", 6: "XGBoost", 12: "XGBoost", 24: "XGBoost"},
    },
    "preprocessing": {
        "scaler": fitted_robust_scaler,
        "hist_imputation_table": train_hist_lookup_df,  # Chỉ tính từ Train
        "wd_to_deg_map": WD_TO_DEG,
        "feature_columns": list_of_feature_names,
        "exog_columns_sarimax": ["DEWP", "PRES", "RAIN", "WSPM", "u_wind", "v_wind"],
        "lag_steps": [0, 1, 2, 3, 6, 12, 24],
        "rolling_windows": [3, 6, 24],
    },
    "models": {
        "multiple_regression": {h: fitted_ridge_h for h in [1, 6, 12, 24]},
        "sarimax": {"Dongsi": fitted_sarimax_dongsi, "Dingling": fitted_sarimax_dingling},
        "random_forest": {h: fitted_rf_h for h in [1, 6, 12, 24]},
        "xgboost": {h: fitted_xgb_h for h in [1, 6, 12, 24]},
    },
    "evaluation_results": {
        "temporal_test": {
            # "ModelName": {h: {"MAE": ..., "RMSE": ..., "MAPE": ..., "R2": ...}}
        },
        "spatial_holdout": {
            # "ModelName": {h: {"Gucheng": {...}, "Dingling": {...}, "Mean": {...}}}
        },
        "threshold_alert_150": {
            # "ModelName": {h: {"Precision": ..., "Recall": ..., "F1": ...}}
        },
    },
    "environmental_insights": {
        "correlation_meteorology": corr_meteo_df,
        "correlation_cross_station": corr_station_df,
        "feature_importance": feat_imp_df,
        "shap_summary": shap_top_features_df,
        "station_summary": station_stats_df,
    },
    "alert_thresholds": [
        {"level": "Tốt", "min": 0, "max": 35, "color": "#00E400"},
        {"level": "Trung bình", "min": 35.1, "max": 75, "color": "#FFFF00"},
        {"level": "Kém", "min": 75.1, "max": 115, "color": "#FF7E00"},
        {"level": "Xấu", "min": 115.1, "max": 150, "color": "#FF0000"},
        {"level": "Rất xấu", "min": 150.1, "max": 250, "color": "#8F3F97"},
        {"level": "Nguy hại", "min": 250.1, "max": 9999, "color": "#7E0023"},
    ],
}
```

---

## 7. YÊU CẦU TRỰC QUAN HÓA BÁO CÁO (300 DPI) & GIẢI THÍCH MÔ HÌNH

Code thực nghiệm phải tự động lưu các biểu đồ độ phân giải **300 dpi** vào `reports/figures/`:
1. **Correlation Heatmap 1:** Tương quan giữa `PM2.5`, các chất ô nhiễm khác và các yếu tố khí tượng (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`).
2. **Correlation Heatmap 2:** Ma trận tương quan chéo nồng độ `PM2.5` giữa 12 trạm quan trắc (chứng minh lan truyền không gian).
3. **Bản đồ trạm quan trắc (Station Spatial Map):** Biểu diễn `(latitude, longitude)` 12 trạm, màu/kích thước điểm thể hiện `PM2.5` trung bình và sai số `RMSE` từng trạm.
4. **Biểu đồ đối chiếu dự báo (Actual vs. Predicted):** So sánh chuỗi thực tế với 4 mô hình trên tập Test (bao gồm 1 đợt khói mù đỉnh > 250 µg/m³).
5. **Biểu đồ giải thích (Feature Importance & SHAP):**
   - `SHAP Beeswarm Plot` trên XGBoost (chứng minh chiều tác động thuận/nghịch của khí tượng & lag).
   - `SHAP Dependence Plot` (khớp nối tốc độ gió `WSPM` × hướng gió `u_wind/v_wind` / điểm sương `DEWP`).
   - `SHAP Waterfall Plot` giải thích 1 giờ khói mù cực đoan tại `Dongsi`.

---

## 8. ĐẶC TẢ 6 CHỨC NĂNG DASHBOARD (STREAMLIT)

Ứng dụng tại `app/streamlit_app.py` (đọc trực tiếp từ `models/air_quality_pipeline_v1.joblib` và `data/processed/`):
1. **Bản đồ trạm quan trắc:** Folium Map 12 trạm theo màu ngưỡng `PM2.5`, popup thông số khí tượng & cảnh báo.
2. **Dashboard tổng quan:** Bộ lọc trạm, vùng (`Urban/Suburban/Rural`), khoảng thời gian; KPI (mean, max, % giờ > 150 µg/m³, hướng gió chủ đạo) + biểu đồ chuỗi thời gian.
3. **Phân tích tương quan:** Heatmap ô nhiễm – khí tượng, tương quan chéo giữa các trạm, biểu đồ hoa gió (Wind Rose).
4. **Heatmap biến thiên:** Bản đồ nhiệt `PM2.5` theo **Giờ × Tháng** và **Trạm × Tháng**.
5. **Dự báo 24 giờ tới:** Chọn trạm và mốc thời gian $t$, vẽ đường dự báo 24 giờ tới của các mô hình, bảng so sánh `MAE / RMSE / MAPE / R2` và giải thích SHAP.
6. **Cảnh báo ngưỡng vượt chuẩn:** Phân loại tự động 6 mức sức khỏe (Tốt $\rightarrow$ Nguy hại) và phát cảnh báo đỏ khi dự báo vượt `150 µg/m³` / cảnh báo khẩn cấp khi vượt `250 µg/m³`.

---

## 9. MÔI TRƯỜNG & THỨ TỰ THỰC THI CHUẨN

- **Môi trường:** Python `3.11`–`3.13` (`.venv`), cài bằng `pip install -r requirements.txt` (bổ sung `shap>=0.45.0`, `pyarrow>=15.0.0`).
- **Thứ tự chạy tái lập:**
  1. `python src/preprocess.py --seed 42 --gap-threshold 20`
  2. `python src/features.py --seed 42`
  3. `python src/train.py --seed 42` $\rightarrow$ xuất `models/air_quality_pipeline_v1.joblib` & `models/experiment_summary.json`
  4. `python src/explain.py --seed 42` $\rightarrow$ xuất biểu đồ SHAP & báo cáo 300 dpi
  5. `streamlit run app/streamlit_app.py` $\rightarrow$ chạy Dashboard 6 chức năng.

---

## 10. KHÓA KẾT QUẢ & CHECKSUM (RESULTS & REPRODUCIBILITY LOCK)

### 10.1. Tiến độ dự án
- [x] **Bước 1 — Khảo sát & EDA:** Hoàn tất (`notebooks/01-data-inspection.ipynb`, `notebooks/02-eda-analysis.ipynb`, `docs/eda_notes.md`).
- [ ] **Bước 2 — Tiền xử lý & Tạo đặc trưng:** `PENDING_RUN`
- [ ] **Bước 3 — Huấn luyện 4 mô hình + Spatial Holdout + Đóng gói `.joblib`:** `PENDING_RUN`
- [ ] **Bước 4 — Biểu đồ báo cáo 300 dpi & SHAP:** `PENDING_RUN`
- [ ] **Bước 5 — Dashboard Streamlit 6 chức năng:** `PENDING_RUN`

### 10.2. Bảng Khóa Kết Quả — Temporal Test (`2016-09-01` – `2017-02-28`)
| Mô hình | Horizon | MAE ($\mu\text{g/m}^3$) | RMSE ($\mu\text{g/m}^3$) | MAPE (%) | $R^2$ | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Persistence (Naive) | 1h / 6h / 24h | `PENDING` | `PENDING` | `PENDING` | `PENDING` | Chờ chạy |
| Multiple Regression (Ridge) | 1h / 6h / 24h | `PENDING` | `PENDING` | `PENDING` | `PENDING` | Chờ chạy |
| SARIMAX (trạm đại diện) | 1h / 6h / 24h | `PENDING` | `PENDING` | `PENDING` | `PENDING` | Chờ chạy |
| Random Forest | 1h / 6h / 24h | `PENDING` | `PENDING` | `PENDING` | `PENDING` | Chờ chạy |
| XGBoost | 1h / 6h / 24h | `PENDING` | `PENDING` | `PENDING` | `PENDING` | Chờ chạy |


- SARIMAX là mô hình cục bộ (fit riêng từng trạm), KHÔNG tham gia Spatial Holdout.
- Bảng so sánh riêng: tất cả mô hình (Persistence, Ridge, SARIMAX, RF, XGBoost)
  đánh giá trên đúng 2 trạm Dongsi và Dingling, cùng giai đoạn Test.
- Bảng toàn hệ thống (12 trạm) chỉ gồm Persistence, Ridge, RF, XGBoost.
### 10.3. Bảng Khóa Kết Quả — Spatial Holdout (`Gucheng` & `Dingling`)
| Mô hình | Horizon | `Gucheng` (Urban) MAE / RMSE | `Dingling` (Rural) MAE / RMSE | Mean Spatial Holdout MAE / RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Multiple Regression (Ridge) | 6h / 24h | `PENDING` | `PENDING` | `PENDING` |
| Random Forest | 6h / 24h | `PENDING` | `PENDING` | `PENDING` |
| XGBoost | 6h / 24h | `PENDING` | `PENDING` | `PENDING` |

### 10.4. Khóa Checksum hiện vật (SHA-256)
```yaml
lock_version: "1.0.0-pre-training"
random_seed: 42
artifacts_sha256:
  beijing_clean.parquet: "PENDING_RUN"
  beijing_features.parquet: "PENDING_RUN"
  air_quality_pipeline_v1.joblib: "PENDING_RUN"
  experiment_summary.json: "PENDING_RUN"
```

---

