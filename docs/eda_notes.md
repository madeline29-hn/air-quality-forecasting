# Ghi chú Phân tích Khám phá Dữ liệu (EDA Notes)
---

## 1. Tổng quan Dữ liệu & Tính toàn vẹn Trục thời gian
- **Nguồn dữ liệu:** Beijing Multi-Site Air-Quality Data Set (UCI #501), gồm **12 trạm quan trắc** đo theo tần suất **1 giờ/lần** từ `2013-03-01 00:00:00` đến `2017-02-28 23:00:00` (4 năm = 35.064 giờ/trạm $\Rightarrow$ tổng cộng **420.768 bản ghi**).
- **Tính toàn vẹn:** Không có bản ghi trùng lặp `(station, datetime)`, không có bước nhảy thời gian bất thường (trục thời gian liên tục đúng bước `1h`).
- **Chuẩn hóa Portable Input Schema:** Đã gắn tọa độ địa lý (`latitude`, `longitude`) và phân vùng (`Urban`: 8 trạm, `Suburban`: 3 trạm, `Rural`: 1 trạm) từ `data/stations.json`.

---

## 2. Dữ liệu thiếu & Phân tích Độ dài Khoảng trống (`01_missing_values.png`)
- **Tỷ lệ thiếu theo biến:**
  - **Nhóm chất ô nhiễm:** `CO` (**4,92%**), `O3` (**3,16%**), `NO2` (**2,88%**), `SO2` (**2,14%**), biến mục tiêu `PM2.5` (**2,08%** — 8.739 giờ), `PM10` (**1,53%**).
  - **Nhóm khí tượng gần như đầy đủ:** `wd` (0,43%), `DEWP` (0,10%), `TEMP` (0,09%), `PRES` (0,09%), `RAIN` (0,09%), `WSPM` (0,08%).
- **Tỷ lệ thiếu trung bình theo trạm:** Cao nhất là `Shunyi` (2,03%), `Dongsi` (1,81% — riêng `CO` thiếu 9,1%), `Huairou` (1,78%); đầy đủ nhất là `Nongzhanguan` (0,97%) và `Gucheng` (1,12%).
- **Phân bố độ dài khoảng trống theo ngưỡng `GAP_THRESHOLD = 20` giờ (kiểm chứng Tsokov et al., 2022):**

| Biến | Tổng giờ thiếu | Số đoạn thiếu | Đoạn ngắn ($\le 20\text{h}$) | Đoạn dài ($> 20\text{h}$) | % giờ thuộc đoạn dài | Đoạn dài nhất |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CO` | 20.701 | 4.767 | 4.667 | **100** | **54,5%** | **1.517 giờ** (~63 ngày) |
| `O3` | 13.277 | 4.550 | 4.485 | **65** | 33,1% | 497 giờ |
| `NO2` | 12.116 | 3.743 | 3.671 | **72** | 41,6% | 900 giờ |
| `SO2` | 9.021 | 2.846 | 2.783 | **63** | 38,9% | 457 giờ |
| `PM2.5` | 8.739 | 2.837 | 2.779 | **58** | **33,2%** | **343 giờ** (~14 ngày) |
| `PM10` | 6.449 | 2.321 | 2.284 | **37** | 29,4% | 343 giờ |
| **6 biến khí tượng** (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`, `wd`) | 318 – 1.822 | 200 – 1.439 | 100% | **0** | **0,0%** | 5 – 13 giờ |

- **Quyết định tiền xử lý (Chống rò rỉ tương lai):**
  - Toàn bộ 6 biến khí tượng có đoạn khuyết tối đa chỉ 5–13 giờ $\Rightarrow$ điền an toàn bằng nội suy tuyến tính (`TEMP`, `PRES`, `DEWP`, `RAIN`, `WSPM`) và `ffill`/`bfill` (`wd`).
  - Nhóm chất ô nhiễm có 29%–55% số giờ thiếu rơi vào các đoạn mất dữ liệu kéo dài hàng trăm đến 1.517 giờ $\Rightarrow$ áp dụng **Hybrid Imputation (ngưỡng 20 giờ)**: đoạn $\le 20\text{h}$ dùng nội suy tuyến tính; đoạn $> 20\text{h}$ dùng trung bình giữa giá trị liền trước và trung bình lịch sử cùng `(month, day, hour)` **chỉ tính từ tập Train**.

---

## 3. Phân phối PM2.5, Ngoại lai & Phân hóa Không gian (`02_pm25_station_distribution.png`)
- **Phân phối lệch phải mạnh:** `Skewness = 2,01`, giá trị cực đại đạt **999,0 µg/m³** (`Wanshouxigong`) và **957,0 µg/m³** (`Wanliu`).
- **Phân hóa rõ rệt theo phân vùng (`Urban > Suburban > Rural`):**
  - Toàn bộ 8 trạm `Urban` đứng đầu về trung bình và trung vị, dẫn đầu là `Dongsi` (mean **86,19**; median 61,0; p95 260,0; **16,94%** giờ > 150 µg/m³), `Wanshouxigong` (mean 85,02; 16,31% > 150), `Nongzhanguan` (mean 84,84; 16,55% > 150).
  - Nhóm `Suburban` (`Shunyi`, `Huairou`, `Changping`) thấp hơn rõ rệt và trạm nền `Rural` (`Dingling`) có phân phối thấp nhất toàn hệ thống.
- **Quyết định tiền xử lý & chuẩn hóa:**
  - **Tuyệt đối không xóa hoặc cắt ngọn (clip) ngoại lai** vì các đỉnh > 150 µg/m³ chính là các đợt khói mù nghiêm trọng cần mô hình dự báo và phát cảnh báo đỏ.
  - Sử dụng **`RobustScaler`** (fit duy nhất trên tập Train) cho các mô hình nhạy thang đo (`Multiple Regression`, `SARIMAX`) để tránh đỉnh 999 µg/m³ làm méo thang đo.

---

## 4. Tính Mùa vụ, Chu kỳ Thời gian & Khóa Phân chia Train / Val / Test (`03_temporal_seasonality.png`)
- **Chu kỳ theo mùa:** Ô nhiễm đạt đỉnh mạnh vào mùa **Thu – Đông** (tháng 10 đến tháng 3, nặng nhất tháng 11, 12, 1 do mùa sưởi ấm và nghịch nhiệt); thấp nhất vào mùa hè (tháng 7 – tháng 8).
- **Chu kỳ theo giờ trong ngày (Heatmap Giờ × Tháng):** `PM2.5` tăng cao từ 19h đến 3h sáng hôm sau (đỉnh tháng 12 lúc 20h–23h đạt **126–131 µg/m³**; tháng 1 lúc 21h–1h đạt **117–119 µg/m³**) và hạ thấp vào khung 14h–17h (thấp nhất tháng 8 lúc 16h–17h khoảng **49–50 µg/m³**).
- **Kiểm chứng phân chia tuần tự 3 tập (Zero Overlap — không xáo trộn):**

| Tập dữ liệu | Khoảng thời gian | Số dòng (%) | Giờ/trạm | PM2.5 Mean | Median | P95 | Max | % > 150 µg/m³ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `2013-03-01` – `2016-02-29` | 315.648 (75,02%) | 26.304 | 80,36 | 56,0 | 242,0 | 999,0 | 15,18% |
| **Validation** | `2016-03-01` – `2016-08-31` | 52.992 (12,59%) | 4.416 | 64,16 | 49,0 | 178,0 | 474,0 | 6,92% |
| **Test** | `2016-09-01` – `2017-02-28` | 52.128 (12,39%) | 4.344 | **92,18** | 58,0 | **286,0** | 835,0 | **21,25%** |

- **Nhận xét quan trọng:** Tập **Test** rơi trọn vào mùa Thu – Đông (tỷ lệ giờ > 150 µg/m³ lên tới **21,25%**, gấp hơn 3 lần Validation 6,92%), tạo thành bài kiểm tra khắc nghiệt (stress test) thực tế cho khả năng dự báo đỉnh ô nhiễm và cảnh báo ngưỡng.
- **Quyết định đặc trưng thời gian:** Tạo mã hóa chu kỳ `sin/cos` cho `hour`, `month`, `dayofweek`, cờ mùa sưởi ấm `is_heating_season` (`month in [11, 12, 1, 2, 3]`), biến trễ `lag` (0, 1, 2, 3, 6, 12, 24h) và thống kê trượt `rolling` (3h, 6h, 24h).

---

## 5. Khớp nối Ô nhiễm – Khí tượng & Tác động Hướng gió (`04_correlation_and_wind.png`)
- **Tương quan Pearson với `PM2.5`:**
  - **Dương mạnh (các chất đồng phát thải):** `PM10` ($r = 0,884$), `CO` ($r = 0,790$), `NO2` ($r = 0,667$), `SO2` ($r = 0,482$).
  - **Khí tượng & `O3`:** `WSPM` (tốc độ gió) có tương quan âm rõ nhất ($r = -0,272$ — gió mạnh khuếch tán bụi), `O3` ($r = -0,150$), `TEMP` ($r = -0,131$), `DEWP` ($r = +0,115$ — độ ẩm cao thúc đẩy tích tụ hạt thứ cấp); `PRES` ($+0,019$) và `RAIN` ($-0,014$) gần như không có tương quan tuyến tính đơn biến nhưng vẫn mang thông tin phi tuyến quan trọng cho mô hình cây.
- **Tác động hướng gió (`wd`):**
  - **Hướng gió tích tụ ô nhiễm mạnh nhất:** `ESE` (**102,01 µg/m³**, $n = 23.705$), `E` (**101,71 µg/m³**, $n = 29.104$), `ENE` (**97,83 µg/m³**, $n = 33.539$), tiếp theo là `SE`, `SSE` — đưa khối khí ẩm và khí thải công nghiệp từ vùng đồng bằng phía Đông – Nam vào Bắc Kinh.
  - **Hướng gió làm sạch không khí nhất:** Nhóm Tây Bắc `NW` (~**51 µg/m³**), `NNW`, `WNW` (đều < 60 µg/m³) — gió khô lạnh tốc độ cao từ phía Bắc/Tây Bắc giúp xua tan khói bụi nhanh chóng.
- **Quyết định đặc trưng khớp nối & chống rò rỉ:**
  - Chuyển 16 hướng gió sang góc phương vị ($0^\circ \text{–} 360^\circ$) và kết hợp với `WSPM` thành vector gió `u_wind`, `v_wind` cùng `wd_sin`, `wd_cos`.
  - Tạo đặc trưng khớp nối khí tượng – ô nhiễm: `temp_dewp_spread = TEMP - DEWP` và `pm25_x_wspm = PM2.5(t) * WSPM(t)`.
  - **Chống rò rỉ cùng thời điểm:** Khi dự báo `PM2.5` tại $t + h$, chỉ sử dụng giá trị quá khứ ($\le t$) của `PM10`, `CO`, `NO2`, `SO2`, `O3`.

---

## 6. Tương quan Chéo giữa 12 Trạm & Thiết kế Spatial Holdout (`05_cross_station_correlation.png`, `06_station_spatial_map.png`)
- **Tương quan không gian rất cao giữa 12 trạm:**
  - Tương quan Pearson trung bình của mỗi trạm với 11 trạm còn lại dao động từ **0,829** đến **0,917**, chứng minh bụi mịn `PM2.5` tại Bắc Kinh chịu chi phối mạnh bởi cơ chế lan truyền vùng (regional transport).
  - **Nhóm trung tâm đô thị đồng biến chặt nhất:** `Guanyuan` (mean $r = 0,917$), `Aotizhongxin` ($0,914$), `Dongsi` ($0,910$); 3 cặp trạm có tương quan cao nhất là `Dongsi – Guanyuan` ($r = 0,969$), `Tiantan – Wanshouxigong` ($r = 0,967$) và `Dongsi – Nongzhanguan` ($r = 0,964$).
  - **Trạm nền tách biệt nhất:** `Dingling` (Rural, mean $r = 0,829$), với 3 cặp tương quan thấp nhất hệ thống là `Dingling – Wanshouxigong` ($r = 0,778$), `Dingling – Tiantan` ($r = 0,790$) và `Dingling – Nongzhanguan` ($r = 0,795$).
- **Cơ sở khóa cặp trạm Spatial Holdout (`Gucheng` & `Dingling`):**
  - Trên giai đoạn Test (`09/2016 – 02/2017`): `Gucheng` (**Urban**, mean **99,81 µg/m³**, 23,22% giờ > 150) đại diện cho vùng đô thị ô nhiễm nặng, trong khi `Dingling` (**Rural**, mean **71,73 µg/m³**, 15,40% giờ > 150) đại diện cho vùng nền nông thôn sạch và ít tương quan nhất với trung tâm.
  - Đánh giá **Spatial Holdout Error** trên đồng thời 2 trạm đối cực này (huấn luyện trên 10 trạm còn lại, không dùng One-Hot tên trạm mà dùng `latitude`, `longitude`, `zone_encoded`) giúp kiểm định khách quan khả năng tổng quát hóa không gian của mô hình.
