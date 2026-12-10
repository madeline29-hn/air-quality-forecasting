# ĐỀ CƯƠNG CHI TIẾT ĐỀ TÀI NGÀNH TOÁN ỨNG DỤNG (ĐỊNH HƯỚNG BA / QA)

## 1. Thông tin chung & Tên đề tài đề xuất

Tùy theo trọng tâm muốn nhấn mạnh với hội đồng, bạn có thể chọn một trong hai tên đề tài sau:

* **Hướng nhấn mạnh Toán ứng dụng – AI:** *Ứng dụng các mô hình học máy trên dữ liệu mất cân bằng trong bài toán dự đoán lỗi phần mềm (Software Defect Prediction) hỗ trợ lập kế hoạch kiểm thử.*
* **Hướng nhấn mạnh Hệ thống – QA/BA:** *Xây dựng hệ thống đánh giá rủi ro lỗi phần mềm và hỗ trợ phân bổ nguồn lực kiểm thử bằng mô hình học máy.*

### Mức độ đáp ứng tiêu chí Trường Đại học Sài Gòn (SGU)
* **Ứng dụng AI:** Sử dụng các mô hình học máy phân lớp (Logistic Regression, Random Forest, XGBoost) kết hợp kỹ thuật giải thích mô hình (SHAP).
* **Sản phẩm chạy được:** Đóng gói mô hình vào Web App tương tác (Python + Streamlit) cho phép tải file, chấm điểm rủi ro, giải thích nguyên nhân và xuất kế hoạch phân bổ giờ kiểm thử.
* **Tài liệu đặc tả (Spec):** Đầy đủ bộ tài liệu phân tích thiết kế hệ thống (SRS, BPMN/Activity Diagram, Use Case, ERD) và bộ kịch bản kiểm thử (Test Plan, Test Cases).
* **Dataset chuẩn đã công bố:** Sử dụng bộ dữ liệu **NASA MDP** (`PC1`, `KC1`, `CM1`, `JM1`) đã được cộng đồng nghiên cứu kiểm chứng, tuyệt đối không dùng AI tự sinh dữ liệu.
* **Làm chủ mô hình:** Tập trung giải thích bản chất toán học của các độ đo mã nguồn, thuật toán cân bằng dữ liệu SMOTE và các thước đo đánh giá trên dữ liệu lệch lớp.

---

## 2. Dàn ý chi tiết báo cáo (Cấu trúc chuẩn SGU)

> **Lưu ý quy trình viết:** Hoàn thiện dàn ý trước, lắp nội dung theo thứ tự **Chương 2 $\rightarrow$ Chương 3 $\rightarrow$ Chương 1 $\rightarrow$ Chương 4**, và **viết Phần Mở đầu / Tổng quan sau cùng** khi đã có kết quả thực nghiệm đầy đủ.

| Phần / Chương | Nội dung trọng tâm | Vai trò chấm điểm |
| :--- | :--- | :--- |
| **Mở đầu** *(viết sau cùng)* | Lý do chọn đề tài, mục tiêu, đối tượng & phạm vi nghiên cứu, phương pháp nghiên cứu, đóng góp thực tiễn. | Xác định rõ bài toán QA/BA và giá trị thực tiễn của đề tài. |
| **Chương 1: Cơ sở lý thuyết** | Bài toán Software Defect Prediction & độ đo tĩnh mã nguồn (McCabe, Halstead); Lý thuyết xử lý dữ liệu mất cân bằng (SMOTE); Nền tảng toán học các mô hình (Logistic Regression, Random Forest, XGBoost); Độ đo đánh giá lệch lớp (Recall, F1-Score, ROC-AUC, PR-AUC) và giải thích mô hình (SHAP). | **Trọng tâm Toán ứng dụng** — chứng minh hiểu sâu cơ chế thuật toán. |
| **Chương 2: Dữ liệu và Thực nghiệm mô hình** | Khảo sát bộ dữ liệu công bố **NASA MDP**; Quy trình tiền xử lý, làm sạch, xử lý mất cân bằng (so sánh Không cân bằng vs. SMOTE vs. Class Weight); Huấn luyện, tinh chỉnh siêu tham số và so sánh hiệu năng giữa các mô hình; Phân tích SHAP tìm chỉ số mã nguồn gây bug nhiều nhất. | Chứng minh tính khách quan khoa học bằng số liệu thực nghiệm. |
| **Chương 3: Đặc tả nghiệp vụ (Spec) và Hiện thực sản phẩm** | Tài liệu đặc tả yêu cầu hệ thống (SRS), sơ đồ quy trình nghiệp vụ QA (BPMN/Activity), sơ đồ Use Case, thiết kế CSDL (ERD); Kiến trúc ứng dụng Web (Python + Streamlit) tích hợp mô hình AI tốt nhất từ Chương 2. | **Trọng tâm Sản phẩm & Spec** — đáp ứng tiêu chí sản phẩm chạy được và tài liệu phân tích. |
| **Chương 4: Kiểm thử và Đánh giá** | Lập kế hoạch kiểm thử (Test Plan), thiết kế bộ Test Case kiểm thử chức năng ứng dụng (UI/Logic) và kiểm chứng độ ổn định của đầu ra mô hình; Đánh giá hiệu quả thực tế (chỉ số PofB20). | Thể hiện tư duy **QA** bài bản và tính ứng dụng thực tế. |
| **Kết luận & Hướng phát triển** | Tóm tắt kết quả đạt được, hạn chế của mô hình và hướng mở rộng (tích hợp CI/CD, GitHub Actions). | Khép lại báo cáo logic, khách quan. |

---

## 3. Dữ liệu chuẩn & Trọng tâm Toán học

### 3.1. Bộ dữ liệu thực nghiệm (NASA MDP)
* **Nguồn dữ liệu:** Chọn 2–3 tập dữ liệu tiêu biểu như `KC1`, `PC1`, `CM1` hoặc `JM1` từ kho lưu trữ PROMISE / Kaggle.
* **Lưu ý xử lý dữ liệu (điểm cộng lớn):** Sử dụng phiên bản đã làm sạch (**Cleaned NASA MDP** theo chuẩn Shepperd et al., 2013) hoặc trình bày rõ bước tự loại bỏ các bản ghi trùng lặp và mâu thuẫn nhãn trong Chương 2.

### 3.2. Các độ đo tĩnh mã nguồn (Software Metrics)
* **Độ phức tạp Cyclomatic của McCabe:**
  $$V(G) = E - N + 2P$$
  Trong đó $E$ là số cạnh, $N$ là số nút, và $P$ là số thành phần liên thông trong đồ thị luồng điều khiển. Giá trị $V(G)$ càng cao đồng nghĩa số nhánh rẽ (`if/else/loop`) càng phức tạp và xác suất phát sinh lỗi càng lớn.
* **Độ đo Halstead:** Đo lường khối lượng, độ khó và công sức lập trình dựa trên số lượng toán tử (operators) và toán hạng (operands) trong mã nguồn.

### 3.3. Toán học xử lý mất cân bằng dữ liệu (SMOTE)
Trong thực tế, số mô-đun có lỗi thường chỉ chiếm khoảng $10\% \text{ – } 20\%$. Kỹ thuật **SMOTE** (Synthetic Minority Over-sampling Technique) khắc phục bằng cách nội suy tuyến tính sinh mẫu thiểu số mới giữa một điểm $x_i$ và láng giềng gần nhất $x_{zi}$ của nó:

$$x_{\text{new}} = x_i + \lambda \cdot (x_{zi} - x_i), \quad \lambda \in [0, 1]$$

* **Quy tắc chống rò rỉ dữ liệu (Data Leakage):** Chỉ áp dụng SMOTE trên tập huấn luyện (`Train set`) sau khi đã chia dữ liệu, tuyệt đối không áp dụng trước khi chia `Train/Test`.

### 3.4. Thước đo đánh giá mô hình & Hiệu quả QA
* **Lý do không dùng Accuracy làm thước đo chính:** Nếu $90\%$ mô-đun không lỗi, mô hình luôn dự đoán "Không lỗi" vẫn đạt Accuracy $90\%$ nhưng bỏ sót $100\%$ bug. Trong QA, bỏ sót bug (False Negative) gây thiệt hại lớn hơn cảnh báo nhầm (False Positive), do đó ưu tiên **Recall**, **F1-Score**, **ROC-AUC** và **PR-AUC**.
* **Đánh giá hiệu quả nghiệp vụ (PofB20):** Tính tỷ lệ phần trăm số bug phát hiện được khi chỉ kiểm thử top $20\%$ mô-đun có rủi ro cao nhất do mô hình xếp hạng, chứng minh khả năng tiết kiệm nguồn lực thực tế cho đội QA.

---

## 4. Đặc tả Sản phẩm chạy được & Bộ tài liệu Spec

### 4.1. Sản phẩm chạy được (Web App Python + Streamlit)
Đóng gói mô hình đã huấn luyện (`.pkl` hoặc `.joblib`) thành ứng dụng web gồm 4 chức năng chính:

1. **Tải dữ liệu & Kiểm tra hợp lệ (Upload & Validation):** Cho phép QA tải file `.csv` chứa thông số các mô-đun của một bản phát hành (Release); tự động kiểm tra thiếu cột, sai kiểu dữ liệu hoặc giá trị âm bất hợp lý.
2. **Chấm điểm rủi ro & Phân mức ưu tiên (Risk Scoring):** Xuất bảng xếp hạng từng mô-đun kèm xác suất phát sinh lỗi ($0\% \text{ – } 100\%$) và tự động gắn nhãn ưu tiên kiểm thử:
   * **High:** $\ge 70\%$
   * **Medium:** từ $40\%$ đến $< 70\%$
   * **Low:** $< 40\%$
3. **Giải thích nguyên nhân (Explainable AI – SHAP):** Khi chọn một mô-đun bị cảnh báo rủi ro cao, hệ thống hiển thị biểu đồ chỉ rõ các chỉ số mã nguồn nào đẩy xác suất lỗi lên cao để BA/QA trao đổi với đội lập trình.
4. **Gợi ý phân bổ nguồn lực QA & Xuất báo cáo:** Người dùng nhập tổng số giờ kiểm thử hiện có của nhóm (ví dụ: 40 giờ), ứng dụng tự tính toán số giờ phân bổ cho từng nhóm mô-đun theo tỷ trọng rủi ro và xuất file kế hoạch kiểm thử (`.csv` hoặc `.xlsx`).

### 4.2. Bộ tài liệu Đặc tả (Spec) đi kèm
* **Tài liệu SRS rút gọn:** Mô tả mục tiêu nghiệp vụ, tác nhân sử dụng (QA Lead, BA, Developer), danh sách Yêu cầu chức năng (FR) và Yêu cầu phi chức năng (NFR như thời gian phản hồi $< 3$ giây cho 1.000 dòng, ngưỡng Recall tối thiểu).
* **Hệ thống sơ đồ phân tích thiết kế:**
  * *Sơ đồ BPMN / Activity Diagram:* So sánh quy trình lập kế hoạch kiểm thử thủ công (As-Is) với quy trình có hỗ trợ AI đánh giá rủi ro (To-Be).
  * *Sơ đồ Use Case & Sequence Diagram:* Thể hiện luồng tương tác từ lúc tải file dữ liệu đến khi nhận kết quả dự đoán và biểu đồ SHAP.
  * *Sơ đồ ERD:* Thiết kế các bảng lưu lịch sử đánh giá (`Release`, `Module_Metrics`, `Prediction_Result`, `Test_Allocation`) nếu tích hợp thêm cơ sở dữ liệu nhẹ (SQLite).
* **Tài liệu Kiểm thử (QA Artifacts):** Bảng Test Plan và tối thiểu 15–20 Test Case (phủ các trường hợp hợp lệ, file lỗi định dạng, giá trị biên, file rỗng và kiểm tra tính nhất quán giữa xác suất dự đoán với nhãn rủi ro).

---

## 5. Lộ trình thực hiện gợi ý (6 tuần)

* **Tuần 1 – 2 (Dữ liệu & Thực nghiệm):** Tải tập `PC1` và `KC1` (NASA MDP), khám phá dữ liệu (EDA), viết notebook so sánh Logistic Regression, Random Forest, XGBoost kết hợp SMOTE; lưu mô hình tốt nhất và các biểu đồ đánh giá.
* **Tuần 3 – 4 (Thiết kế Spec & Dựng sản phẩm):** Vẽ sơ đồ Use Case, Activity/BPMN, ERD; xây dựng ứng dụng Streamlit kết nối mô hình đã lưu và thực thi bộ Test Case kiểm thử sản phẩm.
* **Tuần 5 – 6 (Hoàn thiện báo cáo):** Viết Chương 2 (Thực nghiệm) và Chương 3 (Spec & Sản phẩm) trước, sau đó hoàn chỉnh Chương 1 (Lý thuyết), Chương 4 (Kiểm thử), cuối cùng mới viết **Phần Mở đầu** và **Kết luận**.