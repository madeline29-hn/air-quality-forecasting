# Ghi chú Phân tích Khám phá Dữ liệu (EDA Notes)

## 1. Dữ liệu thiếu (Missing Values)
- **Tổng quan bộ dữ liệu:** 12 trạm, 420.768 bản ghi theo giờ (01/03/2013 – 28/02/2017).
- **Biến thiếu nhiều nhất:** `CO` (4,92%), `O3` (3,16%), `NO2` (2,88%), `SO2` (2,14%), biến mục tiêu `PM2.5` thiếu **2,08%**, `PM10` (1,53%).
- **Nhóm biến khí tượng gần như đầy đủ:** `wd` (0,43%), `DEWP` (0,10%), `TEMP` (0,09%), `PRES` (0,09%), `RAIN` và `WSPM` (< 0,1%).
- **Theo trạm:** Thiếu trung bình nhiều nhất là `Shunyi` (2,03%), `Dongsi` (1,81% — riêng cột `CO` thiếu 9,1%), `Huairou` (1,78%); đầy đủ nhất là `Nongzhanguan` (0,97%) và `Gucheng` (1,12%).
- **Quyết định cho Ngày 3:** Áp dụng nội suy tuyến tính theo trục thời gian (`interpolate(method='time')`) cho từng trạm với các khoảng trống ngắn; biến hướng gió `wd` điền bằng `ffill/bfill` trong từng trạm.

## 2. Phân phối PM2.5 và Ngoại lai (Outliers)
- **Phân phối lệch phải mạnh:** `Skewness = 2.01`, giá trị cực đại đạt **999,0 µg/m³** (tại trạm `Wanshouxigong`; `Wanliu` đạt 957,0 µg/m³).
- **Phân hóa rõ rệt theo không gian (`Urban > Suburban > Rural`):**
  - Toàn bộ 8 trạm `Urban` đứng đầu về trung vị và trung bình, dẫn đầu là `Dongsi` (mean 86,19; median 61,0; p95 260,0; **16,94%** số giờ vượt ngưỡng 150 µg/m³), `Wanshouxigong` (mean 85,02; 16,31% > 150), `Nongzhanguan` (mean 84,84; 16,55% > 150).
  - Nhóm `Suburban` (`Shunyi`, `Huairou`, `Changping`) thấp hơn rõ rệt và trạm nền `Rural` (`Dingling`) có phân phối thấp nhất toàn hệ thống.
- **Quyết định cho Ngày 3:** **Không xóa ngoại lai** vì các đỉnh > 150 µg/m³ chính là các đợt khói mù nghiêm trọng cần mô hình cảnh báo; giữ đánh giá đồng thời MAE và RMSE, đồng thời chọn ít nhất 1 trạm `Urban` và 1 trạm `Suburban/Rural` làm tập kiểm thử **Spatial Holdout**.

## 3. Tính mùa vụ và chu kỳ thời gian (Temporal Patterns)
- **Chu kỳ theo mùa:** Ô nhiễm đạt đỉnh mạnh vào mùa Thu – Đông (tháng 10 đến tháng 3, nặng nhất là tháng 11, 12, 1 do mùa sưởi ấm và nghịch nhiệt); thấp nhất vào mùa hè (tháng 7 – tháng 8).
- **Chu kỳ theo giờ trong ngày:** Trên Heatmap Giờ × Tháng, `PM2.5` tăng cao từ 19h đến 3h sáng hôm sau (cao nhất tháng 12 lúc 20h–23h đạt **126–131 µg/m³**; tháng 1 lúc 21h–1h đạt **117–119 µg/m³**) và giảm thấp vào khung 14h–17h (thấp nhất tháng 8 lúc 16h–17h chỉ khoảng **49–50 µg/m³**).
- **Quyết định cho Ngày 3:** Tạo đặc trưng chu kỳ `sin/cos` cho `hour` và `month`; tạo biến trễ `lag` (1h, 2h, 3h, 6h, 12h, 24h) và thống kê trượt `rolling mean/std` (3h, 6h, 24h).

## 4. Tương quan chất ô nhiễm & khí tượng
- **Tương quan dương mạnh với `PM2.5`:** `PM10` ($r = 0.884$), `CO` ($r = 0.790$), `NO2` ($r = 0.667$), `SO2` ($r = 0.482$).
- **Tương quan với khí tượng và `O3`:** `WSPM` (tốc độ gió) có tương quan âm rõ nhất ($r = -0.272$ — gió mạnh giúp khuếch tán bụi), `O3` ($r = -0.150$), `TEMP` ($r = -0.131$), `DEWP` ($r = 0.115$); `PRES` ($0.019$) và `RAIN` ($-0.014$) gần như không có tương quan tuyến tính trực tiếp.
- **Lưu ý chống rò rỉ dữ liệu (Data Leakage):** Tuy `PM10`, `CO`, `NO2` tương quan rất cao với `PM2.5` cùng thời điểm, nhưng khi dự báo `PM2.5` ở thời điểm $t + h$ chỉ được dùng giá trị quá khứ (`lag`) của các chất ô nhiễm này.

## 5. Tác động hướng gió (`wd`)
- **Hướng gió mang nồng độ `PM2.5` cao nhất:** `ESE` (**102,01 µg/m³**, $n = 23.705$), `E` (**101,71 µg/m³**, $n = 29.104$), `ENE` (**97,83 µg/m³**, $n = 33.539$), theo sau là nhóm gió Đông Nam (`SE`, `SSE`) — mang khối không khí ẩm/ô nhiễm từ vùng đồng bằng và công nghiệp phía Đông – Nam.
- **Hướng gió làm sạch không khí nhất:** Nhóm gió Tây Bắc (`NW`, `NNW`, `WNW`, trung bình đều dưới 60 µg/m³, thấp nhất là `NW` quanh ~51 µg/m³) — gió khô lạnh tốc độ cao từ phía Bắc/Tây Bắc giúp xua tan khói bụi.
- **Quyết định cho Ngày 3:** Chuyển `wd` (16 hướng) sang góc phương vị (độ) và kết hợp với `WSPM` thành 2 thành phần vector gió `u_wind` và `v_wind` để mô hình học được cả hướng lẫn cường độ gió.
