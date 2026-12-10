# Dự báo Chất lượng Không khí & Phân tích Môi trường

Đề tài thực tập xây dựng hệ thống phân tích dữ liệu đa trạm, dự báo nồng độ PM2.5 trong 24 giờ tới và cảnh báo ngưỡng ô nhiễm dựa trên bộ dữ liệu **Beijing Multi-Site Air Quality** (UCI #501).

## Mô hình & Chỉ số đánh giá
- **Baseline:** Multiple Regression
- **Mô hình chính:** SARIMAX, Random Forest, XGBoost
- **Thước đo:** MAE, RMSE, Spatial Holdout Error

## Chức năng hệ thống
1. Bản đồ trạm quan trắc
2. Dashboard tổng quan theo bộ lọc
3. Phân tích tương quan ô nhiễm – khí tượng
4. Heatmap biến thiên theo thời gian và trạm
5. Dự báo chất lượng không khí 24 giờ tới
6. Cảnh báo ngưỡng vượt chuẩn

## Hướng dẫn cài đặt nhanh
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt


---

## 6. Kích hoạt môi trường ảo và kiểm tra Git

Quay lại Terminal của VS Code và chạy tuần tự 4 lệnh sau để cài toàn bộ thư viện trong `requirements.txt` và kiểm tra xem `.gitignore` đã hoạt động đúng chưa:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
git init
git status