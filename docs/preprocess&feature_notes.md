# Ghi chú kỹ thuật — Bước 2: Tiền xử lý & Tạo đặc trưng

---

## 1. Mục tiêu

Biến 12 file `PRSA_Data_*.csv` thành bảng đặc trưng sẵn để huấn luyện (Bước 3), tuân thủ quy tắc chống rò rỉ của `Specification-Context.md` (Mục 0, 3, 4).

## 2. Đầu vào / đầu ra

| Loại | Tên | Ghi chú |
| :--- | :--- | :--- |
| Vào | `PRSA_Data_<Trạm>_20130301-20170228.csv` (12 file) | Tự tìm trong `--raw-dir`; nếu là `.zip` thì tự giải nén |
| Ra | `processed/beijing_clean_<mode>.parquet` (hoặc `.pkl`) | Dữ liệu sau điền khuyết, kèm cờ `is_imputed_*` |
| Ra | `processed/beijing_features_<mode>.parquet` (hoặc `.pkl`) | 58 đặc trưng + `y_1..y_24` + `y_1_obs..y_24_obs` |
| Ra | `models/preprocessing_<mode>.joblib` | 2 scaler, bảng lịch sử, danh sách cột, bản đồ hướng gió |
| Ra | `qc_step2.json` | Báo cáo kiểm tra + SHA-256 các file (điền Mục 10.4) |

`<mode>` ∈ {`tsokov`, `causal`}. Nếu máy không có `pyarrow` thì lưu `.pkl` thay cho `.parquet`.

## 3. Quy trình

1. **Đọc & chuẩn hóa trục thời gian:** ghép 12 file, tạo `datetime`, reindex về lưới 1 giờ liên tục cho từng trạm. Hướng gió `wd` đổi sang góc bằng `WD_TO_DEG`.
2. **Điền khuyết lai (ngưỡng `GAP_THRESHOLD = 20` giờ)** cho 11 biến liên tục:
   - Khoảng trống ≤ 20 giờ: nội suy tuyến tính.
   - Khoảng trống > 20 giờ: `(v_trước + TB_lịch_sử(tháng, ngày, giờ)) / 2`.
   - Dự phòng: TB `(tháng, giờ)` → `ffill/bfill` → trung vị Train.
   - Bảng lịch sử **chỉ tính từ Train** và chỉ từ giá trị quan sát thật.
   - `wd`: `ffill` rồi `bfill`.
3. **Đặc trưng** (Mục 3.2 của spec, 58 cột): khí tượng, vector gió (`u_wind`, `v_wind`, `wd_sin/cos`), lag, diff, rolling, chu kỳ thời gian, `is_heating_season`, `latitude/longitude/zone_encoded`. Mọi đặc trưng chỉ dùng thông tin tại thời điểm ≤ t.
4. **Mục tiêu:** `y_h = PM2.5(t+h)`, `h = 1..24`. Cờ `y_h_obs = True` khi PM2.5 tại t+h là giá trị quan sát thật.
5. **Chia tập:** Train `≤ 2016-02-29 23:00`, Val `≤ 2016-08-31 23:00`, Test còn lại. Bỏ 24 giờ đầu mỗi trạm (chưa đủ lịch sử cho `lag_24` và `rolling_24`).
6. **Scaler:** `RobustScaler` fit chỉ trên Train; hai bản: 12 trạm và 10 trạm (loại `Gucheng`, `Dingling`) cho Spatial Holdout.

## 4. Hai chế độ điền khuyết

| | `tsokov` (bản chính) | `causal` (bản đối chứng) |
| :--- | :--- | :--- |
| Quy tắc | Đúng bài gốc | Giống bài gốc ở Train; ở Val/Test chỉ dùng quá khứ |
| Khoảng ngắn | Nội suy tuyến tính (dùng cả giá trị **sau** khoảng trống) | Giữ giá trị hợp lệ liền trước (ffill) |
| Khoảng dài | `(v_trước + TB lịch sử)/2` | Từ giờ thứ 21 trong khoảng trống trở đi mới trộn với TB lịch sử |
| Rò rỉ tương lai | Có thể (qua nội suy) | Không |

**Lý do giữ cả hai:** nội suy tuyến tính tại giờ t dùng giá trị ở sau t, nên đặc trưng có thể "thấy" tương lai. Báo cáo chênh lệch MAE giữa hai chế độ như một thí nghiệm bổ sung (ablation).

Lưu ý nhỏ: ở chế độ `causal`, khi khoảng trống bắc qua ranh giới Train/Val, quy tắc nhân quả áp dụng từ dòng đầu tiên của Val.

## 5. Các thay đổi so với spec gốc

| # | Nội dung | Lý do |
| :--- | :--- | :--- |
| 1 | Thêm cờ `is_imputed_<biến>` và `y_h_obs`; chỉ tính chỉ số trên dòng có `y_h_obs = True` | Tránh điểm số đẹp giả do đo trên giá trị đã điền |
| 2 | Thêm chế độ `causal` | Kiểm chứng tác động của nội suy dùng giá trị tương lai |
| 3 | Mục tiêu `y_1..y_24` thay cho 4 mốc | Dashboard vẽ đường dự báo 24 giờ liên tục (cần 24 mô hình XGBoost) |
| 4 | Hàm `get_xy()` có "purge" ranh giới | Dòng cuối Train có mục tiêu t+h rơi sang Val nếu không loại |
| 5 | Hai bản scaler (12 và 10 trạm) | Spatial Holdout không được dùng thống kê của trạm giữ lại |

## 6. Kiểm tra chất lượng tự động

Script dừng (`assert`) nếu: còn NaN sau điền khuyết, còn NaN trong đặc trưng, hoặc `y_h` lệch so với `PM2.5(t+h)` (kiểm tra mẫu ngẫu nhiên với h = 1, 6, 24).
Script **cảnh báo** (không dừng) nếu tỷ lệ thiếu hoặc số dòng mỗi tập lệch so với `eda_notes.md`.

**Kiểm thử rò rỉ** (`--leakage-test`): làm hỏng toàn bộ dữ liệu sau `2016-10-15 00:00` (đổi giá trị, thêm NaN, xáo hướng gió), chạy lại pipeline, rồi so sánh. Yêu cầu:
- Đặc trưng của mọi dòng có `datetime ≤ 2016-10-15` không đổi.
- `y_24` của các dòng có `t+24 ≤ mốc` không đổi.
- Scaler không đổi.

Trên dữ liệu thật tại mốc `2016-10-15 00:00` `(381.036 dòng)`, cả `tsokov và causal` đều đạt 0 dòng thay đổi `(PASSED: true)` vì tại đúng mốc cắt này không có khoảng trống khuyết thiếu bắc ngang.

## 7. Cách chạy

**Kaggle:** `Create → New Notebook → File → Import Notebook` → tải `kaggle_step2.ipynb` → `Add Input` (dataset Beijing Multi-Site Air-Quality, 12 file CSV) → `Run All` → `Save Version → Save & Run All`. Không cần GPU hay Internet.

**Máy cá nhân / Colab:**
```bash
python src/step2_pipeline.py --raw-dir data/raw --out-dir outputs --mode both --leakage-test
```
Tham số: `--mode {tsokov,causal,both}`, `--gap-threshold 20`, `--seed 42`.

**Dùng ở Bước 3:**
```python
import step2_pipeline as P
X_tr, y_tr, _ = P.get_xy(feats, "train", h=6)   # chỉ dòng có mục tiêu quan sát thật
X_va, y_va, _ = P.get_xy(feats, "val", h=6)
X_te, y_te, _ = P.get_xy(feats, "test", h=6)
```
`get_xy(..., observed_only=False)` giữ cả dòng có mục tiêu là giá trị đã điền (chỉ dùng cho huấn luyện nếu cần, không dùng để chấm điểm).

## 8. Hạn chế đã biết

- Đã chạy và kiểm chứng trên đủ 12 trạm Bắc Kinh trên Kaggle (qc_step2.json), số liệu chi tiết ghi ở Mục 9
- **Hồi quy Ridge và SARIMAX cần scaler;** cây (RF, XGBoost) không bắt buộc. Dùng `scaler_all_stations` hoặc `scaler_holdout10` tùy thí nghiệm.
- **Khoảng trống bắc qua ranh giới tập:** ở chế độ `tsokov`, nội suy có thể dùng giá trị của tập sau; đây là hành vi gốc của bài, ghi rõ trong báo cáo.
- **Đặc trưng `zone_encoded`, `latitude`, `longitude`** thay cho One-Hot tên trạm để mô hình tổng quát hóa sang trạm mới.
## 9. Kết quả thực tế (điền sau lần chạy đầu trên Kaggle)

| Mục | Kỳ vọng (từ EDA) | Thực tế |
| :--- | :---: | :---: |
| PM2.5 thiếu (%) | 2,08 | 2,08 |
| CO / O3 / NO2 / SO2 / PM10 thiếu (%) | 4,92 / 3,16 / 2,88 / 2,14 / 1,53 | 4,92 / 3,16 / 2,88 / 2,14 / 1,53 |
| Số dòng Train / Val / Test (trước khi bỏ 24h đầu) | 315.648 / 52.992 / 52.128 | 315.648 / 52.992 / 52.128 |
| Số dòng đặc trưng Train / Val / Test | — | 315.360 / 52.992 / 52.128 |
| Tỷ lệ mục tiêu h=6 quan sát thật (Train / Val / Test) | — | 97.98% / 97.54% / 97.95% |
| Kiểm thử rò rỉ `tsokov` (số dòng đổi) | — | 0 (PASSED=True) |
| Kiểm thử rò rỉ `causal` (số dòng đổi) | 0 | 0 (PASSED=True) |

**SHA-256 (cập nhật vào Mục 10.4 của `AI_PROJECT_CONTEXT.md`):**
```yaml
beijing_clean_tsokov.parquet: "55cc2e841ae3af2cc300d02bd2307c2d8698ee48b9e33c35bb6fb20c25d017fe"  # 6.9 MB
beijing_features_tsokov.parquet: "6e16e811830619c3c3d7af007aabaa292885e2ff5839e237ece0a8bd2536c349"  # 44.4 MB
preprocessing_tsokov.joblib: "2b72a65b45c5951039d22414c32d63d4ba11e23e8144e6fc9322d4e5c1a4e774"  # 2.7 MB
beijing_clean_causal.parquet: "375d7b662a579eb286040c3c851dd9bd4198d41bd5ff3fad2c6fd94f30c4cf58"  # 6.9 MB
beijing_features_causal.parquet: "3f973926901caff16a2eaeed0ace2f14582487e6f202d8b4e06692170991515e"  # 43.8 MB
preprocessing_causal.joblib: "461d87db263ee0772bdbb409626ec8daebf0454667fe4c8579cb921da0b279f4"  # 2.7 MB
```