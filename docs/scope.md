# Phạm vi Đề tài: Dự báo Chất lượng Không khí & Phân tích Môi trường

## 1. Dữ liệu & Biến mục tiêu
- Nguồn: Beijing Multi-Site Air Quality (UCI #501, 12 trạm quan trắc, dữ liệu theo giờ, 03/2013 – 02/2017, 420.768 dòng).
- Biến mục tiêu chính: Nồng độ PM2.5 (ug/m^3).
- Tầm dự báo: 24 giờ tiếp theo theo từng trạm.

## 2. Mô hình & Chỉ số đánh giá
- Baseline: Multiple Regression.
- Mô hình chính: SARIMAX, Random Forest, XGBoost.
- Chỉ số đánh giá: MAE, RMSE, Spatial Holdout Error.

## 3. Danh sách 6 chức năng hệ thống
1. Bản đồ trạm: Hiển thị vị trí 12 trạm theo tọa độ và mức ô nhiễm hiện tại.
2. Dashboard tổng quan: KPI và biểu đồ biến thiên theo bộ lọc trạm, thời gian.
3. Phân tích tương quan: Mối quan hệ giữa các chất ô nhiễm và yếu tố khí tượng.
4. Heatmap: Bản đồ nhiệt cường độ ô nhiễm theo giờ trong ngày, tháng và trạm.
5. Dự báo 24 giờ: Biểu đồ dự báo 24 giờ tới cho từng trạm và đối chiếu mô hình.
6. Cảnh báo ngưỡng: Phân loại mức độ an toàn/nguy hại và cảnh báo khi PM2.5 vượt chuẩn.
