# Gói kết hợp 2 nhánh phát hiện đánh giá giả

Thư mục này ghép **nhánh text** (ViSoBERT, đọc nội dung review tiếng Việt) và **nhánh hành vi** (LightGBM, xem thói quen đăng bài của người viết) thành một quy trình chạy được trên một file review:

```
Review ─► [1. Text]      ViSoBERT chấm nội dung → p_spam, loại spam
            │
            ▼  (tra theo người viết)
         [2. Hành vi]    5 chỉ số của ĐÚNG người viết, xếp hạng so với 1,85 triệu người Electronics
            │            (< 5 review trong file → "chưa đủ dữ liệu")
            ▼
         [3. Sản phẩm]   nhiều tài khoản mới dồn vào 1 sản phẩm trong 7 ngày?
            │
            ▼
         [Bảng quyết định]  → bình thường / review xấu / nghi viết khéo / cần xem / rất nghi / chưa đủ dữ liệu
```

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `chay_ket_hop.py` | Script chạy chính |
| `mo_hinh/text_visobert/` | Model text ViSoBERT (V2 multiclass seed 42, macro-F1 0,7785) — **~375 MB, không có trong git** |
| `mo_hinh/hanh_vi_khu_trung.pkl` | 6 model hành vi train trên Electronics **đã khử trùng** — **không có trong git** |
| `mo_hinh/tham_chieu_hanh_vi.npz` | Phân bố tham chiếu (Electronics đã khử trùng) của các chỉ số, để xếp hạng người dùng |
| `ma_nguon/` | Bản chép các module cần thiết từ `code/` và `text/` |
| `vi_du_dau_vao.csv` | **Dữ liệu tự tạo để minh hoạ** (29 review, 11 người) |
| `ket_qua_vi_du/` | Kết quả chạy trên ví dụ |
| `tests/` | 10 test (`pytest tests`) |
| `bao_cao/BAO_CAO_KET_HOP.md`, `.html` | **Báo cáo tổng hợp** (số liệu sau khi làm sạch dữ liệu) |

## Cách chạy

Dùng môi trường của nhánh text (đã có torch CPU):

```
cd goi_ket_hop
python -m pip install -r requirements.txt     # lần đầu
python chay_ket_hop.py vi_du_dau_vao.csv ket_qua_vi_du
```

**File đầu vào** (CSV, UTF-8), mỗi dòng một review:

| Cột | Bắt buộc | Ý nghĩa |
|---|---|---|
| `user_id` | ✔ | Mã người viết |
| `product_id` | ✔ | Mã sản phẩm |
| `rating` | ✔ | Số sao 1–5 |
| `thoi_gian` | ✔ | `YYYY-MM-DD HH:MM` |
| `comment` | ✔ | Nội dung review tiếng Việt |
| `da_mua` | | `True`/`False` — cần cho chỉ số "chưa mua mà review" |
| `diem_tb_sp` | | Điểm trung bình **công khai** của sản phẩm trên sàn |
| `so_danh_gia_sp` | | Số lượt đánh giá **công khai** của sản phẩm |

`diem_tb_sp` và `so_danh_gia_sp` cần cho chỉ số **khen / chê quá mức** (độ lệch so với đám đông chỉ tính khi sản phẩm có ≥ 10 đánh giá). Thiếu hai cột này, hai chỉ số đó để **trống** thay vì ra số sai.

**Đầu ra:**
- `ket_qua_tung_review.csv`: mỗi review có `p_spam`, `ten_lop` (loại spam), 5 chỉ số hành vi `xh_*` (0–1), `sp_bung_no_tk_moi`, `muc`, `hanh_dong`, `ly_do`.
- `ket_qua_theo_nguoi_dung.csv`: mỗi người có số review, tỉ lệ review bị text coi là spam, **5 chỉ số hành vi**, `chi_so_noi_bat` (các chỉ số lọt top 10 %, kèm vai trò và mức tin cậy), mức nặng nhất.
- `co_gui_di`, `nguon_quyet_dinh`: review có được gửi đi xem không, và quyết định này lấy từ đâu (xem mục dưới).

## Quyết định học được: LR và XGBoost (thay bảng đặt tay)

Kế hoạch: `bao_cao/PLAN_quyet_dinh_hoc.md`. Đầu vào của hai model là các cột gói đã tính sẵn:
- điểm chữ: `p_spam_quyet_dinh`;
- hai chỉ số hành vi: `xh_T_burst`, `xh_T_demoter`;
- chưa đủ dữ liệu;
- các tín hiệu: cùng 1 ngày, khoảng ngắn, chép nội dung, cấu kết, bùng nổ tài khoản mới;
- log số review.

**1. Học** (cần một file có nhãn):
```
python goi_ket_hop/chay_ket_hop.py du_lieu.csv ket_qua      # chạy gói như thường
# thêm cột 'nhan' vào ket_qua/ket_qua_tung_review.csv: 1 = giả, 0 = thật, để trống = bỏ qua
python goi_ket_hop/hoc_quyet_dinh.py ket_qua/ket_qua_tung_review.csv --cot_nhan nhan
```
Script học làm các bước sau:
- Chia theo người, 60/20/20.
- Chọn siêu tham số trên val.
- Chọn ngưỡng làm F1 lớn nhất trên val.
- Chấm test một lần, kèm khoảng tin cậy 95 %.
- Lưu `mo_hinh/quyet_dinh_hoc.joblib`, kèm báo cáo `.json`.

Script in ra số review giả ở val và test cùng khoảng tin cậy. Khoảng càng rộng thì model càng kém tin cậy.

**2. Dùng:** chạy `chay_ket_hop.py` như cũ.
- **Có** `mo_hinh/quyet_dinh_hoc.joblib`: thêm `diem_lr`, `diem_xgb`, `co_lr`, `co_xgb`. **`co_gui_di` theo XGBoost**, `nguon_quyet_dinh = xgb`, `ly_do` ghi thêm điểm XGB. Cột `muc` của bảng đặt tay vẫn giữ để tham khảo.
- **Chưa có** file: gói báo ra màn hình, `co_gui_di = muc ∈ {rat_nghi, can_xem, nghi_viet_kheo, review_xau}`, `nguon_quyet_dinh = bang_tay`. Kết quả như các bản trước.

**Tình trạng (2026-11-22):** chưa có model thật. Model sẽ học trên dataset tiếng Việt khi có. Không học trên YelpZip, vì khác ngôn ngữ, khác nhãn và sẽ mang thói quen Yelp sang.

## 5 chỉ số hành vi và vai trò

Mỗi chỉ số tính theo đúng công thức gán nhãn của đồ án, rồi xếp hạng **so với 1,85 triệu người Electronics** (0,95 = cao hơn 95 % người dùng). Vai trò được đặt theo kết quả kiểm chứng trên YelpZip (nhãn lọc độc lập của Yelp):

| Chỉ số | Đo gì | Vai trò | Bằng chứng |
|---|---|---|---|
| **Đăng dồn dập** (`xh_T_burst`) | Tỉ lệ review đăng sát nhau trong 2 / 7 ngày, nhịp đăng thất thường | **Ra quyết định** (top 10 % = bất thường, từ v8; trước đó top 5 %) | AUC 0,71 so nhãn Yelp; đứng vững sau khử trùng |
| Khen quá mức (`xh_T_promoter`) | Hay chấm cao hơn điểm trung bình sản phẩm | Chỉ báo cáo (từ v7 bỏ mức `theo_doi`) | Trên Yelp, nhóm top 5 % bị lọc gấp 2,6 lần. Nhưng ở v6, người viết thuê trên Amazon (Hollenbeck) không khen lệch hơn người thường (lift ≈ 1), và trên Amazon 2018 lift chỉ 1,1 |
| Chê quá mức (`xh_T_demoter`) | Hay chấm thấp hơn điểm trung bình sản phẩm | Chỉ báo cáo | Yếu ở mọi bộ (lift ≤ 1,4) |
| Chưa mua mà review (`xh_T_unverified`) | Tỉ lệ review không xác minh mua hàng | Chỉ báo cáo | v6: **ngược hướng** với review giả kiểu "mua rồi được hoàn tiền" (lift 0,3–0,5), vì loại này vẫn hiện "đã mua" |
| Lặp trên biến thể (`xh_T_variant_spam`) | Review lặp lại trên cùng sản phẩm / biến thể trong đợt dồn | Chỉ báo cáo | v6: không có tín hiệu (0,4–0,9) |

Chi tiết: `bao_cao/KIEM_CHUNG_V6.md` và `bao_cao/CAI_TIEN_V7.md` trong repo nghiên cứu.

## Người có < 5 review trong file (v7)

Mỗi tín hiệu được xếp vào một trong ba vai trò: mạnh (tính vào quyết định), yếu, hoặc chỉ ghi lý do.

| Tín hiệu | Vai trò | Bằng chứng |
|---|---|---|
| Text spam (`p_spam ≥ 0,5`) | mạnh | ViSpamReviews |
| Mọi review trong 1 ngày / khoảng hoạt động ngắn | mạnh | YelpZip (v5) |
| **Chép nội dung của tài khoản khác** (Jaccard ≥ 0,8, review ≥ 8 từ) | mạnh | YelpZip, người < 5 review: lift 2,41 [2,10–2,74] ở cả hai nửa |
| Cùng review ≥ 3 sản phẩm với một tài khoản khác trong 3 ngày | chỉ ghi lý do | lift 1,7, dưới mức 2 cần có |
| Chưa mua; sản phẩm bùng nổ tài khoản mới | **yếu**: không tự đẩy mức, chỉ nâng "cần xem" lên "rất nghi" khi đã có tín hiệu mạnh | v6 |

Cách quyết định:
- ≥ 2 tín hiệu mạnh → **rất nghi**.
- 1 tín hiệu mạnh → **cần xem**, hoặc **rất nghi** nếu có thêm tín hiệu yếu.
- Không có tín hiệu mạnh → **chưa đủ dữ liệu**. Tín hiệu yếu (nếu có) vẫn được ghi trong `ly_do`.

Cột `da_mua`: nếu > 99 % review là "đã mua", gói in cảnh báo vì cột không phân biệt được gì. Shopee chỉ cho đánh giá trong 30 ngày sau khi đơn hàng hoàn thành, tức đánh giá gắn với đơn mua; điều này mới xác nhận gián tiếp qua blog của Shopee.

Vì sao không cho mọi chỉ số cùng ra quyết định: thử trên YelpZip, coi khen/chê quá mức **ngang hàng** với dồn dập làm tăng số review bắt được (59 % → 63 %) nhưng nhóm "rất nghi" **kém chính xác hẳn** (24,9 % → 16,7 % bị lọc thật).

T_ring (nhóm cấu kết) **không có trong gói**: cần so tập sản phẩm giữa người dùng trên cả sàn.

## Kết quả trên dữ liệu ví dụ

| Người dùng | Tình huống | Chỉ số nổi bật | Kết luận |
|---|---|---|---|
| KHACH_THAT_01 | 6 review cụ thể, rải 2 năm | — | bình thường |
| KHACH_THAT_02 | 5 review + 1 review "ib zalo… mã giảm giá" | — | chỉ review quảng cáo bị bắt (**text**) |
| TK_DONG_DAP_01 | 5 review 5★ khen chung chung trong 17 phút, trên sản phẩm chỉ được 3,3★ | dồn dập 94,8 % (lọt top 10 %), khen quá mức 100 % (chỉ báo cáo) | 5 review sạch → **nghi viết khéo**, review spam → **rất nghi** |
| TK_CHUYEN_CHE_01 | 5 review 1★, chưa mua, trên sản phẩm 4,6★ | **chê quá mức 100 %, chưa mua 100 %** | từ v13: **kiểm tra sau** (ưu tiên thấp nhất, không tự gửi đi); trước v13 là bình thường |
| TK_MOI_01…06 | 6 tài khoản mới, cùng 1 sản phẩm trong 2 ngày, chưa mua | chưa đủ dữ liệu | 4 tài khoản viết text spam → **rất nghi** (text + nâng mức nhờ bùng nổ / chưa mua); 2 tài khoản viết text sạch → chưa đủ dữ liệu, lý do vẫn ghi "sản phẩm đang bùng nổ" |
| KHACH_MOI_07 | 1 review bình thường | chưa đủ dữ liệu | chưa đủ dữ liệu |

## Cấu hình và lý do

- **Xếp hạng so với Electronics, không so trong file**: file nhỏ chỉ có vài người nên "top 5 %" trong file vô nghĩa.
- **Dùng công thức nhãn (điểm proxy), không dùng điểm model** để xếp hạng: các model được thiết kế không nhìn cột dùng để gán nhãn (chống rò rỉ) và dựa nhiều vào đặc trưng bối cảnh cả sàn (độ phổ biến sản phẩm…). Trên file nhỏ các đặc trưng này lệch hẳn (vd độ phổ biến = 0 so với trung vị 1.724 ở Electronics) và model T_burst cho mọi người ~0,96–0,98. Điểm model T_burst vẫn ghi ở `T_burst_diem_model` để tham khảo khi chạy trên dữ liệu cả sàn.
- Ngưỡng: `p_spam ≥ 0,5` là spam; xếp hạng `≥ 0,90` là nổi bật (top 10 %, từ v8); bùng nổ = ≥ 5 review người mới trong 7 ngày **và** ≥ 50 % review người mới của sản phẩm; cờ bùng nổ tự tắt nếu file phủ dưới 270 ngày (file ngắn thì sản phẩm nào có ≥ 5 review cũng "dồn vào 7 ngày").
  - v6–v7: định nghĩa này chỉ bắt được 2–10 % các đợt tấn công cài giả, vì điều kiện 50 % gần như không bao giờ đạt ở sản phẩm có nhiều review.
  - v7 đã thử 14 định nghĩa thay thế: so với nhịp review của chính sản phẩm, hoặc đếm số tuyệt đối có ngưỡng tương đối. Không định nghĩa nào vừa bắt được sản phẩm mua review vừa ít báo nhầm. Vì vậy cờ chỉ được giữ làm tín hiệu yếu.

### Thay đổi ở v13 (bao_cao/KIEM_CHUNG_V13.md mục 7–8; người dùng chọn 06/11/2026)

| Công tắc | Mặc định | Ý nghĩa |
|---|---|---|
| `DUNG_E1B_BU` (chay_ket_hop.py) | `True` | Cờ dồn dập E1b, vá thêm: mọi review nằm trong 7 ngày thì không bị trừ điểm vì "đều đặn". Trước đây người đăng mỗi ngày đúng 1 review chỉ được 0,80 nên lọt. `False` = E1b như v5. |
| `DUNG_E1A` | `False` | Bỏ hẳn neo khoảng cách (E1a). Ưu tiên hơn `DUNG_E1B_BU` khi bật. |
| `CHE_KIEM_TRA_SAU`, `MOC_CHE_KIEM_TRA_SAU` | `True`, 0,95 | Review bình thường của người ≥ 5 review chê lệch quá mức → mức `kiem_tra_sau` (ưu tiên thấp nhất). Cần cột `diem_tb_sp` và `so_danh_gia_sp`. |
| `MANG_SP_GHI_LY_DO` | `False` | Tín hiệu mạng sản phẩm (sản phẩm có nhiều người viết chung với sản phẩm khác, so với sản phẩm cùng độ phổ biến) luôn ghi ở `ket_qua_theo_san_pham.csv` (cột `sp_mang_nhieu_nguoi_chung`, `mang_degree`). `True` = ghi thêm lý do trên từng review; tắt vì trên Yelp lý do này ở 23 % review và các review đó bị lọc ít hơn. Cần ≥ 20 sản phẩm trong file. |
| `SOM_CUC_DOAN_KIEM_TRA_SAU` | `True` | Người chỉ có 1 review trong file, review chưa gửi đi, review sớm (7 tháng đầu của sản phẩm) **và** 1★/5★ **và** lệch hẳn so với review khác của sản phẩm → `kiem_tra_sau`. Cần file ≥ 365 ngày. |
| `MOC_THEO_NHOM` (ket_hop_3_tang.py) | `False` | Người ≥ 10 review cần ≥ 0,95 mới bị cờ dồn dập; 5–9 review giữ 0,90. |

## Giới hạn

- **Không có số đánh giá cho phần ghép trên dữ liệu tiếng Việt**: chưa có bộ dữ liệu Việt có cả nội dung, mã người dùng và nhãn. Kiến trúc ghép được kiểm chứng trên YelpZip với model text tiếng Anh thay thế.
- Nhánh hành vi train trên Amazon (tiếng Anh, Mỹ), **chưa kiểm chứng trên sàn Việt Nam**.
- Người có **< 5 review trong file** không được chấm hành vi.
- Khen / chê quá mức cần `diem_tb_sp`, `so_danh_gia_sp`; chưa mua cần `da_mua`.
- Điểm mù đã biết của chỉ số dồn dập: người **chỉ đăng một phiên duy nhất với khoảng cách đều tuyệt đối** (vd đúng 5 phút một bài) xếp hạng thấp hơn thực tế (~0,82).
- `vi_du_dau_vao.csv` là **dữ liệu tự tạo** để minh hoạ, không phải dữ liệu thật.
- Text: review **chỉ nói về shop / giao hàng** bị xếp vào spam loại 2, theo định nghĩa của ViSpamReviews. Ví dụ: "giao hàng hơi chậm nhưng đóng gói kỹ, shop tư vấn nhiệt tình". Ở kịch bản v8, điều này làm 8 / 20 khách thật có ít nhất 1 review "review xấu".
- Cờ dồn dập có 2 vùng (v9): **vùng 5** (xếp hạng ≥ 0,95) và **vùng 10** (0,90–0,95). Cột `vung_dong_dap` ghi `top_5` / `top_5_10`. Trên YelpZip, với review mà không tín hiệu nào khác bắt, tỉ lệ bị lọc tăng từ 1,1 % lên khoảng 3,4–4,1 % ở cả hai vùng (lift 2,8–3,3 ở vùng 10). Vì vậy vùng 10 dùng chung mức "nghi viết khéo" với vùng 5. (v8 từng ghi "gần mức nền", do so nhầm với tỉ lệ nền của cả nhóm, gồm cả review đã bị text bắt.) Hai cờ này **không** nhận ra người viết thuê trên Amazon (Hollenbeck lift 0,5–0,8).
- **Nhãn cho người kiểm duyệt:** điền `dung` / `sai` vào cột `kiem_duyet_ket_luan` (và ghi chú vào `kiem_duyet_ghi_chu`) trong `ket_qua_tung_review.csv`, rồi chạy `python danh_gia_kiem_duyet.py <file>`. Script tính tỉ lệ đúng của từng vùng và từng mức, kèm khoảng tin cậy Wilson 95 %, rồi đề xuất:
  - giữ nguyên;
  - gộp vùng 10 vào vùng 5;
  - bỏ vùng 10 (đặt `VUNG_10_GIONG_VUNG_5 = False` trong `ma_nguon/ket_hop_3_tang.py`, khi đó vùng 10 thành mức `kiem_tra_lai`, ưu tiên thấp).
  - Cần ≥ 50 review đã kiểm ở mỗi vùng.
- Tín hiệu chép nội dung (v11, đã tăng tốc, kết quả vẫn chính xác): ViSpamReviews 19.870 review mất 0,4 giây; YelpZip 608.598 review mất khoảng 3 phút, RAM đỉnh của cả tiến trình 5,4 GB. **Giới hạn:** với text lặp mẫu rất nặng (mọi câu ghép từ một bộ cụm từ nhỏ), hàm chậm đi nhiều: 50.000 câu kiểu này chưa xong sau hơn 7 phút.
