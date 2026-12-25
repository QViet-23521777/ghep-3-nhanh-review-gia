# -*- coding: utf-8 -*-
"""Chạy cả ba nhánh và model ghép trên một file review.

    python du_doan.py vi_du_dau_vao.csv ket_qua_vi_du

Cột bắt buộc: user_id, product_id, rating, thoi_gian (YYYY-MM-DD HH:MM), comment.
Cột tùy chọn: review_id, da_mua, diem_tb_sp, so_danh_gia_sp, la_mau (False = dòng chỉ dùng làm lịch sử người viết).
Kết quả: <thư mục ra>/diem_nghi_tung_review.csv và diem_nghi_theo_san_pham.csv."""
import os
import sys

import joblib
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.abspath(__file__))
GOI = os.path.join(GOC, "goi_ket_hop")
sys.path[:0] = [os.path.join(GOC, "ma_nguon"), GOI]
from ghep import bang_so_do  # noqa: E402
from san_pham_text import TOI_THIEU_COMMENT, tinh  # noqa: E402

BAT_BUOC = ["user_id", "product_id", "rating", "thoi_gian", "comment"]


def du_doan(duong_dan_csv, thu_muc_ra):
    if not os.path.exists(os.path.join(GOI, "mo_hinh", "text_visobert", "model.safetensors")):
        raise SystemExit("Thiếu model ViSoBERT: xem mục Cài đặt trong README.md để tải model.safetensors")
    os.makedirs(thu_muc_ra, exist_ok=True)
    vao = pd.read_csv(duong_dan_csv, low_memory=False)
    thieu = [c for c in BAT_BUOC if c not in vao]
    if thieu:
        raise SystemExit(f"File đầu vào thiếu cột: {thieu}")
    if "review_id" not in vao:
        vao["review_id"] = [f"r{i}" for i in range(len(vao))]
    if vao.review_id.duplicated().any():
        raise SystemExit("Cột review_id có giá trị trùng")
    tam = os.path.join(thu_muc_ra, "dau_vao_da_chuan.csv")
    vao.to_csv(tam, index=False, encoding="utf-8")

    # Nhánh comment (ViSoBERT) và nhánh hoạt động
    from chay_ket_hop import chay
    chay(tam, thu_muc_ra)
    r = pd.read_csv(os.path.join(thu_muc_ra, "ket_qua_tung_review.csv"), low_memory=False,
                    dtype={"user_id": str, "product_id": str, "review_id": str})
    if "la_mau" in r:
        r = r[r.la_mau.astype(str).str.lower() == "true"].reset_index(drop=True)

    # Nhánh sản phẩm
    so_do_c, so_do_sp = tinh(r, joblib.load(os.path.join(GOC, "mo_hinh", "doan_sao_tiki.joblib")))

    # Ghép
    g = joblib.load(os.path.join(GOC, "mo_hinh", "ghep_lr.joblib"))
    r["diem_nghi"] = g["model"].predict_proba(bang_so_do(r, so_do_c, so_do_sp)[g["cot"]])[:, 1]
    r = r.merge(so_do_sp[["product_id", "so_comment"]], on="product_id", how="left")
    # model chỉ học trên sản phẩm có >= 20 review; ít hơn thì điểm không dùng được
    du = r.so_comment.fillna(0) >= TOI_THIEU_COMMENT
    r["ket_luan"] = np.where(~du, "chua_du_du_lieu", np.where(r.diem_nghi >= g["nguong"], "nghi_gia", "binh_thuong"))
    if not du.all():
        print(f"{int((~du).sum())}/{len(r)} review thuộc sản phẩm có dưới {TOI_THIEU_COMMENT} comment: chưa đủ dữ liệu")
    ra = r[["review_id", "user_id", "product_id", "rating", "comment", "diem_nghi", "ket_luan", "ten_lop"]]
    ra.to_csv(os.path.join(thu_muc_ra, "diem_nghi_tung_review.csv"), index=False, encoding="utf-8-sig")
    sp = r.groupby("product_id").agg(so_review=("review_id", "size"), diem_nghi_tb=("diem_nghi", "mean"),
                                     so_review_nghi_gia=("ket_luan", lambda s: int((s == "nghi_gia").sum()))).reset_index().merge(
        so_do_sp, on="product_id", how="left").sort_values("diem_nghi_tb", ascending=False)
    sp.to_csv(os.path.join(thu_muc_ra, "diem_nghi_theo_san_pham.csv"), index=False, encoding="utf-8-sig")
    os.remove(tam)
    return ra, sp


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    review, san_pham = du_doan(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ket_qua_du_doan")
    print(review[["review_id", "product_id", "rating", "diem_nghi", "ket_luan"]].head(30).round(3).to_string(index=False))
