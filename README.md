# Phát hiện review giả bằng cách ghép ba nhánh

Chương trình đọc một file review và cho mỗi review một **điểm nghi từ 0 đến 1**. Điểm này do Logistic Regression (LR) tính từ 31 số đo của ba nhánh.

```
                 File review (CSV)
        ┌───────────────┼────────────────┐
  Nhánh comment    Nhánh sản phẩm    Nhánh hoạt động
  ViSoBERT đọc     gộp review theo   cách người viết
  từng review      sản phẩm          đăng bài
  11 số đo         7 số đo           12 số đo
        └───────────────┼────────────────┘
             31 số đo (thêm số sao)
                        │
                Model ghép (LR)
                        │
             Điểm nghi từng review
```

## Cài đặt

Đã chạy thử với Python 3.14 trên Windows, chỉ dùng CPU.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Tải model ViSoBERT (390 MB).** File này quá lớn cho Git nên nằm ở mục Releases. Tải `model.safetensors` từ [bản v1.0](https://github.com/QViet-23521777/ghep-3-nhanh-review-gia/releases/tag/v1.0) rồi đặt vào `goi_ket_hop/mo_hinh/text_visobert/`. Có thể dùng GitHub CLI:

```
gh release download v1.0 -R QViet-23521777/ghep-3-nhanh-review-gia -p model.safetensors -D goi_ket_hop/mo_hinh/text_visobert
```

Nếu nhận code qua file zip thì model đã có sẵn, không cần bước này. Mã kiểm tra SHA-256: `814dfd81c49d4161dd9c18d310d5dc0a1e376499e6eb0077282ce285966fd19c`.

## Cách chạy

| Việc | Lệnh |
|---|---|
| Chấm một file review | `python du_doan.py vi_du_dau_vao.csv ket_qua_vi_du` |
| Học lại model ghép và in kết quả test | `python huan_luyen.py` |
| Chạy test phần ghép | `python -m pytest tests` |
| Chạy test hai nhánh comment và hoạt động | `cd goi_ket_hop` rồi `python -m pytest tests` |

**Đầu vào** là CSV mã UTF-8, mỗi dòng một review.

- Cột bắt buộc: `user_id`, `product_id`, `rating`, `thoi_gian` (`YYYY-MM-DD HH:MM`), `comment`.
- Cột tùy chọn: `review_id`, `da_mua`, `diem_tb_sp`, `so_danh_gia_sp`, `la_mau`. Đặt `la_mau = False` cho dòng chỉ dùng làm lịch sử người viết.

**Đầu ra** chính:

- `diem_nghi_tung_review.csv`: `diem_nghi` và `ket_luan` (`nghi_gia`, `binh_thuong`, `chua_du_du_lieu`) của từng review.
- `diem_nghi_theo_san_pham.csv`: điểm trung bình và các số đo của từng sản phẩm.

`vi_du_dau_vao.csv` gồm 240 review của 6 sản phẩm trong tập test (`SP_1`–`SP_3` có mua review giả, `SP_4`–`SP_6` không) và lịch sử người viết. Mã người viết và sản phẩm đã được thay. Model cũng báo nghi nhiều review của `SP_4`, là một ví dụ về báo nhầm.

Điểm có thể lệch nhẹ so với bảng kết quả, vì vài số đo phụ thuộc vào những review khác có trong cùng file.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `du_doan.py` | Chạy cả ba nhánh và model ghép |
| `huan_luyen.py` | Học lại model ghép |
| `ma_nguon/san_pham_text.py` | Nhánh sản phẩm |
| `ma_nguon/ghep.py` | Tạo 31 số đo, định nghĩa model LR |
| `goi_ket_hop/` | Nhánh comment (ViSoBERT) và nhánh hoạt động, kèm model |
| `mo_hinh/` | Model ghép và mô hình đoán số sao từ chữ (học trên Tiki) |
| `du_lieu/so_do_hollenbeck.parquet` | 31 số đo, nhãn và cách chia train/val/test |
| `ket_qua/` | Kết quả so 10 model và các kiểm tra thêm |
| `thi_nghiem/` | Code thí nghiệm gốc, để tham khảo; cần dữ liệu gốc và đường dẫn trên máy tác giả |

## Kết quả

Dữ liệu là 37.264 review của 1.000 sản phẩm trong bộ Hollenbeck, đã dịch sang tiếng Việt. Dữ liệu được chia 60/20/20 theo sản phẩm. Test có 1.622 review có nhãn, trong đó 61% là giả.

| Cách làm | PR-AUC test | ROC-AUC test |
|---|---|---|
| **LR ghép ba nhánh** | **0,936** | **0,913** |
| Bảng quyết định đặt tay | 0,676 | 0,604 |
| Chỉ dùng số sao | 0,663 | 0,600 |

Ở ngưỡng đã chọn trên validation, precision là 0,88 và recall là 0,89.

## Giới hạn

- **Điểm cao chủ yếu do nhận ra sản phẩm mua review giả.** Trong cùng một sản phẩm, model xếp đúng khoảng 68% số cặp review giả–thật (khoảng tin cậy 95%: 60–78%, chỉ có 22 sản phẩm).
- **Chưa kiểm chứng trên review tiếng Việt gốc.** Model học trên bản dịch từ tiếng Anh, nên điểm trên Tiki chỉ để thử nghiệm.
- **Thiếu dữ liệu hoạt động.** 58% review có người viết chưa đủ 5 review để chấm.
- **Cờ "đã mua hàng" thiếu ở 81% review** và được điền mặc định là đã mua.
- **Lịch sử người viết gồm cả review đăng sau** review đang xét.
- **Sản phẩm có dưới 20 comment** được ghi `chua_du_du_lieu`, vì model chỉ học trên sản phẩm có từ 20 review. Không dùng `diem_nghi` của các dòng này.

## Nguồn dữ liệu và model

- Review có nhãn: bộ fake-reviews-data của Hollenbeck và cộng sự, đã dịch sang tiếng Việt.
- Lịch sử người viết: Amazon Reviews 2023.
- Mô hình đoán số sao: học trên comment Tiki.
- Nhánh comment: ViSoBERT, tinh chỉnh trên ViSpamReviews.
