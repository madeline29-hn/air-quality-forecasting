# Ghi chú kỹ thuật — Bước 3: Huấn luyện, đánh giá, Spatial Holdout, đóng gói

**Trạng thái kiểm thử:** Đã chạy hoàn tất bản chính thức trên **Kaggle CPU** với dữ liệu thật 12 trạm Bắc Kinh (`beijing_features_tsokov`, chế độ `tsokov`, `fast_mode = False`, `RANDOM_SEED = 42`). Tổng thời gian chạy: **1.620,7 giây (~27 phút)**. Toàn bộ 5 mô hình (`Persistence`, `Ridge`, `Random Forest`, `XGBoost` 24 mốc, `SARIMAX` 2 trạm + kiểm định `ADF`/`VIF`) và bài kiểm định `Spatial Holdout` đều hoàn tất không lỗi. Chế độ đối chứng `--mode causal` chưa chạy.

---

## 1. Việc script làm

| Phần | Nội dung |
| :--- | :--- |
| **Mô hình** | `Persistence`, `Ridge`, `Random Forest`, `XGBoost`, `SARIMAX` (`Dongsi`, `Dingling`) |
| **Tầm dự báo** | `XGBoost`: `h = 1..24` (24 mô hình, để Dashboard vẽ đường liên tục). `Ridge`, `Random Forest`, `SARIMAX`: `h = 1, 6, 12, 24` |
| **Chấm điểm** | `MAE`, `RMSE`, `MAPE`, $R^2$ trên các dòng có mục tiêu quan sát thật (`y_h_obs = True`); `Precision`, `Recall`, `F1` ở ngưỡng cảnh báo `> 150 µg/m³` |
| **Chọn mô hình tốt nhất** | Theo `MAE` trên tập **Validation**, không nhìn tập Test |
| **Spatial Holdout** | Huấn luyện trên 10 trạm (loại `Gucheng`, `Dingling`), đánh giá trên Test của 2 trạm bị giữ lại tại `h = 6, 24` |
| **Đóng gói** | `models/air_quality_pipeline_v1_tsokov.joblib` (334,2 MB), `models/experiment_summary_tsokov.json` (0,1 MB), `models/checksums_tsokov.json`, `test_predictions_tsokov.pkl` |

---

## 2. Các quyết định cần biết

1. **Early stopping `XGBoost` dùng Validation:** Ở Spatial Holdout, Validation chỉ gồm 10 trạm huấn luyện nên 2 trạm giữ lại không bị "nhìn" gián tiếp. Trên bản chạy thật với trần `n_estimators = 300`, không có mốc nào chạm trần `299` (`best_iteration` dao động `94–277`, cao nhất tại `h = 3` là `277`).
2. **Chuẩn hóa có chọn lọc:** `Ridge` dùng `RobustScaler` (`scaler_all_stations` 12 trạm cho kết quả chính; `scaler_holdout10` 10 trạm cho Spatial Holdout). Các mô hình cây (`Random Forest`, `XGBoost`) nhận đặc trưng gốc.
3. **Baseline vật lý:** `Persistence` lấy `PM2.5_lag_0` (giá trị tại thời điểm `t`) làm dự báo cho mọi `h`.
4. **Cấu hình `Random Forest`:** Chạy đúng spec (`--rf-preset spec`: `n_estimators = 200`, `max_depth = 15`, `min_samples_split = 5`, `min_samples_leaf = 1`). Dung lượng gói tổng `.joblib` đạt **334,2 MB** ($\le 500\text{ MB}$ nhưng vượt giới hạn 100 MB của GitHub nên được chặn qua `.gitignore`). Tùy chọn `--rf-preset light` (`100` cây, sâu `12`, `min_samples_leaf = 5`) dùng khi cần file nhẹ hơn; ở Bước 4 sẽ tách riêng gói nhẹ cho Dashboard Streamlit.
5. **Không tinh chỉnh siêu tham số:** Spec khóa cấu hình để đảm bảo công bằng và tái lập; chỉ `XGBoost` dùng Validation để dừng sớm (`early_stopping_rounds = 30`).
6. **Chi phí tổng quát hóa không gian:** Cột `*_seen_in_training` trong kết quả Holdout là sai số của cùng mô hình ở lần huấn luyện chính (có thấy 2 trạm). Hiệu `MAE_holdout − MAE_seen` phản ánh trực tiếp chi phí triển khai sang trạm mới.

---

## 3. SARIMAX & Kiểm định VIF

* **Kiểm định đa cộng tuyến (`VIF` trên tập Train):** Giữ `TEMP` làm `VIF(TEMP) = 5,558` (> 5) và kéo `DEWP` lên `4,793`. Sau khi loại `TEMP`, toàn bộ 6 biến ngoại sinh đều có `VIF < 3,0` (`DEWP: 2,738`, `PRES: 2,424`, `WSPM: 1,443`, `u_wind: 1,266`, `v_wind: 1,155`, `RAIN: 1,009`).
* **Thiết lập mô hình:** Fit riêng từng trạm trên toàn bộ Train (`--sarimax-train-hours 0`, `low_memory=True`, `maxiter=50`), biến ngoại sinh `DEWP, PRES, RAIN, WSPM, u_wind, v_wind` (đã `RobustScaler`), `order=(1, d, 1)`, `seasonal_order=(1, 0, 1, 24)`. Kiểm định `ADF` cho `d = 0` trên cả `Dongsi` và `Dingling`.
* **Chuẩn hóa & chống rò rỉ thời tiết:** Chuỗi `PM2.5` chuẩn hóa theo trung bình và độ lệch chuẩn Train trước khi fit. Khi dự báo 24 giờ, biến ngoại sinh giữ cố định bằng giá trị quan sát tại `t` (không dùng thời tiết tương lai).
* **Tập con đánh giá & so sánh công bằng:** Quét điểm xuất phát mỗi 25 giờ trong Test (`--sarimax-origin-step 25`), mỗi lần dùng 480 giờ lịch sử với tham số cố định (`res.apply(..., refit=False)`). Bảng `sarimax_comparison_2_stations` chấm cả 5 mô hình trên đúng cùng tập điểm xuất phát đó.
* **Trạng thái hội tụ thực tế:** `Dongsi` fit `308,5s` (`AIC = -1595,2`), `Dingling` fit `248,7s` (`AIC = 689,5`); cả hai đều báo `converged = False` do dừng tại giới hạn `maxiter = 50`. Sai số vẫn ổn định (vượt `Persistence` ở cả 4 mốc về `RMSE` và vượt `Ridge` tại `h = 1`), đủ vai trò baseline thống kê, cần ghi rõ giới hạn `maxiter = 50` trong báo cáo.

---

## 4. Cảnh báo về cách đọc kết quả

* **Hiệu ứng ngoại suy trên `Dingling`:** `Dingling` là trạm `Rural` duy nhất (`zone_encoded = 0`). Khi tách làm Holdout, tập Train 10 trạm chỉ còn `zone_encoded` $\in \{1, 2\}$, nên sai số Holdout tại `Dingling` đã bao gồm chi phí ngoại suy không gian. Tuy vậy, thực tế mức tăng `MAE` chỉ `+0,52` đến `+0,94 µg/m³` ở `h = 6` và `≤ +0,40 µg/m³` ở `h = 24`.
* **Phạm vi kết luận Spatial Holdout:** Mô hình vẫn đọc chuỗi 24 giờ gần nhất (`PM2.5_lag_0..24`) và khí tượng tại chính trạm mới — tức đánh giá khả năng **triển khai sang trạm quan trắc mới không cần huấn luyện lại**, không phải nội suy tại vị trí không có cảm biến.
* **Nghịch lý `MAE` vs. `RMSE` ở tầm xa (`h = 12, 24`):** `XGBoost` tốt nhất về `MAE` nhưng `Ridge` nhỉnh hơn về `RMSE` và $R^2$ do mô hình cây dừng sớm trên Validation (mùa Xuân – Hè) nên dự báo hụt một phần các đỉnh khói mù cực đại mùa Thu – Đông, vốn bị `RMSE` phạt bình phương mạnh.
* **Hụt `Recall` cảnh báo `> 150 µg/m³` ở `h = 12, 24`:** Do hồi quy về trung bình, `XGBoost` đạt `Precision` cao (`0,585–0,701`) nhưng `Recall` ở `h = 24` giảm còn `0,340` (`F1 = 0,430`, thấp hơn `Persistence` `0,490`). Cần tối ưu ngưỡng kích hoạt $\tau < 150$ trên Validation ở Bước 4.
* **Phân biệt bản thử nghiệm:** Các thư mục `fast/` và `fast_sar/` (`fast_mode = True`) chỉ dùng để kiểm chứng code, không đưa số liệu vào báo cáo.

---

## 5. Cách chạy

```bash
# Kaggle: Add Input = output notebook Bước 2
python step3_train.py --in-dir /kaggle/input --out-dir /kaggle/working --mode tsokov
python step3_train.py --in-dir /kaggle/input --out-dir /kaggle/working --mode causal   # đối chứng (tùy chọn)