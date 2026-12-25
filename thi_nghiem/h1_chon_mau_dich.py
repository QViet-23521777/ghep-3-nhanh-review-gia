"""Chon mau Hollenbeck (phuong an A) de nho dich sang tieng Viet.

500 san pham co mua review gia + 500 khong, moi san pham toi da 40 review.
Dieu kien san pham: >= 20 review, khong trung voi bo 75.001 review da dich (amazon_mau_tat_ca_vi_llm.csv).
Trong moi san pham, thu tu uu tien:
  1. review co nhan gan tay nguoi viet (reviewer_labeled_fake / _honest khong trong)
  2. review dang trong [ngay bat dau mua gia - 30 ngay, + 180 ngay] (chi san pham co ngay nay)
  3. ngau nhien phan con lai
Hat 42 co dinh.

Ra (data/can_dich/):
  hollenbeck_can_dich.xlsx  - gui nguoi dich (khong co nhan, khong co link)
  hollenbeck_can_dich.csv   - cung noi dung, UTF-8 co BOM
  hollenbeck_mau_A_day_du.csv - giu tren may: day du cot + nhan (KHONG gui)
"""
import os

import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NGUON = r"D:\Download\hollenbeck_fake\public_reviews_dataset_cleaned.csv"
BO_75K = os.path.join(GOC, "amazon_mau_tat_ca_vi_llm.csv")
RA = os.path.join(GOC, "data", "can_dich")
HAT, SO_SP, TOI_DA, TOI_THIEU = 42, 500, 40, 20
TRUOC, SAU = 30, 180

d = pd.read_csv(NGUON, low_memory=False)
d = d.drop(columns=[c for c in d.columns if "url" in c.lower()])
a = pd.read_csv(BO_75K, usecols=["asin", "product_id"], low_memory=False)
trung = set(a.asin.astype(str)) | set(a.product_id.astype(str))

sp = d.groupby("asin").agg(n=("asin", "size"), gia=("fake_review_product", "first"))
ok = sp[(sp.n >= TOI_THIEU) & ~sp.index.isin(trung)]
chon = pd.concat([ok[ok.gia].sample(SO_SP, random_state=HAT), ok[~ok.gia].sample(SO_SP, random_state=HAT)])
d = d[d.asin.isin(chon.index)].copy()

ngay = pd.to_datetime(d.review_date, errors="coerce")
bd = pd.to_datetime(d.fake_review_campaign_start_date, errors="coerce")
d["_uu_tien"] = np.where(d.reviewer_labeled_fake.notna() | d.reviewer_labeled_honest.notna(), 0,
                         np.where((ngay >= bd - pd.Timedelta(days=TRUOC)) & (ngay <= bd + pd.Timedelta(days=SAU)), 1, 2))
d["_ngau_nhien"] = np.random.default_rng(HAT).random(len(d))
d = d.sort_values(["asin", "_uu_tien", "_ngau_nhien"]).groupby("asin").head(TOI_DA)
d = d.sort_values(["asin", "review_date", "review_id"]).reset_index(drop=True)
d.insert(0, "stt", np.arange(1, len(d) + 1))
d["review_title_vi"] = ""
d["review_text_vi"] = ""
d["ghi_chu"] = ""

os.makedirs(RA, exist_ok=True)
d.drop(columns=["_uu_tien", "_ngau_nhien"]).to_csv(os.path.join(RA, "hollenbeck_mau_A_day_du.csv"),
                                                   index=False, encoding="utf-8-sig")
gui = d[["stt", "review_id", "asin", "review_rating", "review_title", "review_text",
         "review_title_vi", "review_text_vi", "ghi_chu"]].fillna({"review_title": "", "review_text": ""})
gui.to_csv(os.path.join(RA, "hollenbeck_can_dich.csv"), index=False, encoding="utf-8-sig")

hd = pd.DataFrame({"Hướng dẫn": [
    "Dịch 2 cột review_title và review_text sang tiếng Việt, ghi vào review_title_vi và review_text_vi.",
    "Không đổi thứ tự dòng, không xóa dòng, không sửa các cột stt, review_id, asin, review_rating.",
    "Không ghi đè lên cột tiếng Anh.",
    "Giữ nguyên tên riêng, thương hiệu, mã sản phẩm, số đo, đơn vị.",
    "Dịch tự nhiên như người Việt viết đánh giá; giữ giọng văn (khen, chê, viết tắt, lỗi chính tả nhẹ) và emoji.",
    "Không sửa lỗi hay viết lại cho hay hơn, không thêm hoặc bớt ý.",
    "Tiêu đề trống thì để trống. Câu không dịch được thì để trống và ghi lý do vào cột ghi_chu.",
    "Dùng một công cụ dịch duy nhất cho cả file và báo lại tên công cụ (và phiên bản/mô hình nếu có).",
    "Lưu lại đúng định dạng file (.xlsx hoặc .csv UTF-8) khi gửi trả.",
]})
with pd.ExcelWriter(os.path.join(RA, "hollenbeck_can_dich.xlsx"), engine="openpyxl") as w:
    hd.to_excel(w, sheet_name="huong_dan", index=False)
    gui.to_excel(w, sheet_name="can_dich", index=False)

print(f"{len(d):,} review, {d.asin.nunique()} san pham "
      f"({d.groupby('asin').fake_review_product.first().sum()} co mua gia)")
print("uu tien:", d._uu_tien.value_counts().sort_index().to_dict())
print("so tu tieng Anh:", int(gui.review_text.str.split().str.len().sum() + gui.review_title.str.split().str.len().sum()))
