# Ghép 3 nhánh bằng model học được trên Hollenbeck đã dịch: kế hoạch

Viết ngày 2026-12-24, **trước khi chạy**. Người dùng yêu cầu so nhiều model ghép, không chỉ LR và XGBoost. Không sửa `ket_hop_3_tang.py`, không đưa model vào gói, không đổi cột `muc`.

## Dữ liệu

- `data/can_dich/hollenbeck_da_dich.csv`: 37.264 review của 1.000 sản phẩm (500 có mua review giả), đã dịch. Ghép với nhãn theo `review_id` từ `hollenbeck_mau_A_day_du.csv`.
- 46 dòng hỏng (45 chưa dịch, 1 mất dấu) được coi là không có chữ. Nhánh comment và nhánh sản phẩm bỏ qua các dòng này, nhánh hoạt động vẫn dùng.
- Lịch sử người viết lấy từ `data/v6/lich_su_amazon2023.parquet`: 362.031 dòng của 20.352 / 32.791 người. Lịch sử chỉ dùng cho nhánh hoạt động, không có chữ. Dòng lịch sử trùng với review trong mẫu (cùng người, cùng ngày, cùng số sao) bị bỏ.

## Chạy 3 nhánh (không nhánh nào học trên Hollenbeck)

1. **Comment và hoạt động:** chạy `goi_ket_hop/chay_ket_hop.py` trên mẫu cộng lịch sử. ViSoBERT chỉ chấm các dòng có chữ, còn model hành vi dùng bản đã khử trùng sẵn có. Chỉ giữ kết quả của 37.264 dòng mẫu.
2. **Sản phẩm:** chạy công thức bản C (s2–s4, s10) với mô hình đoán sao học lại trên **toàn bộ comment Tiki**, cùng C và class_weight đã chọn ở `s2_ket_qua.json`. Mọi hằng số giữ nguyên: 20 comment, shrink 10, ngưỡng 0,5 và 0,3, khen lặp top 10%. Mức khen lặp nhiều = top 10% tỉ lệ khen lặp trong chính mẫu, vì mẫu không có danh mục Tiki.

## Nhãn và chia dữ liệu

- **Nhãn chính (theo review):** `reviewer_labeled_fake = 1` là giả, `reviewer_labeled_honest = 1` là thật. Dòng không có nhãn tay thì không dùng để học và chấm nhãn chính.
- **Nhãn phụ (theo sản phẩm):** `fake_review_product`. Điểm của sản phẩm là trung bình điểm model trên mọi review của nó.
- Chia theo sản phẩm 60/20/20, phân tầng theo nhãn sản phẩm, hạt 42 (600/200/200 sản phẩm).

## Model so sánh

- **Mốc so sánh:** chỉ số sao; bảng tay (thứ hạng của `muc`); điểm lệch `chenh` của nhánh sản phẩm.
- **Model học:** LR, XGBoost, LightGBM, Random Forest, Extra Trees, HistGradientBoosting, MLP, SVM (RBF), KNN, Naive Bayes.
- Mỗi model có một lưới tham số nhỏ, chọn theo **PR-AUC trên val**. Ngưỡng chọn để F1 lớn nhất trên val.
- **Đầu vào:**
  - Sao.
  - Comment: `p_lop_0..3`, sao theo nội dung, độ lệch sao, chung chung, các cờ, khen lặp.
  - Hoạt động: 5 hạng chỉ số, chưa đủ dữ liệu, cùng 1 ngày, khoảng ngắn, câu kết, chép nội dung, log số review, bùng nổ tài khoản mới.
  - Sản phẩm: `chenh`, `ci_thap`, tỉ lệ cờ, tỉ lệ chung chung, tỉ lệ khen lặp (thay `khen_lap_20` cho gọn, ghi rõ ở báo cáo), log số comment, mức nghi.
- **Bỏ từng nhánh** (với model tốt nhất trên val): bỏ comment, bỏ hoạt động, bỏ sản phẩm.

## Tiêu chí đạt (chốt trước)

1. **Model ghép tốt nhất** là model có PR-AUC trên val cao nhất. Test của **mọi** model đều được báo cáo, và không chọn lại model sau khi xem test.
2. **Học tốt hơn bảng tay** nếu PR-AUC test của model tốt nhất trừ bảng tay có khoảng tin cậy 95% nằm trên 0. Khoảng tin cậy tính bằng bootstrap cặp theo sản phẩm, 1.000 lần.
3. **Nhánh X có đóng góp** nếu PR-AUC test của bản đủ nhánh trừ bản bỏ X có khoảng tin cậy nằm trên 0. Cách tính khoảng tin cậy như trên.
4. **Phải hơn mốc chỉ dùng số sao**, theo cùng cách tính. Nếu không hơn thì ghi rõ là 3 nhánh chưa thêm được gì so với số sao.
5. **Nhãn phụ:** AUC theo sản phẩm của model tốt nhất được so với `chenh`. Phần này chỉ báo cáo, không dùng để quyết định.

## Giới hạn biết trước

- Lịch sử Amazon 2023 có cả review đăng sau review đang xét, nên nhánh hoạt động được nhìn trước tương lai.
- Hollenbeck là tiếng Anh dịch máy, không phải tiếng Việt gốc.
- Nhãn tay là nhãn người viết, không phải nhãn từng review.
- Mẫu ưu tiên review có nhãn tay và review quanh ngày bắt đầu mua giả.
- Bài cài đánh giá giả trên Tiki (bài kiểm tra thứ hai) làm sau, có kế hoạch riêng.
