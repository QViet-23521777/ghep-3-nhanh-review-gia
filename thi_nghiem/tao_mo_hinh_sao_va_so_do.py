# -*- coding: utf-8 -*-
"""Tạo mo_hinh/doan_sao_tiki.joblib và du_lieu/so_do_hollenbeck.parquet từ dữ liệu gốc (KHÔNG kèm trong bài nộp).

    python thi_nghiem/tao_mo_hinh_sao_va_so_do.py <thư mục dự án gốc>"""
import os
import sys

import joblib
import numpy as np
import pandas as pd

NOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(NOP, "ma_nguon"))
from ghep import bang_so_do  # noqa: E402
from san_pham_text import MoHinhDoanSao, tinh  # noqa: E402

DU_AN = sys.argv[1]
tk = pd.read_parquet(os.path.join(DU_AN, "data", "tiki", "san_pham_text", "comment.parquet"), columns=["comment", "rating"])
sao = MoHinhDoanSao().hoc(tk.comment, tk.rating)
joblib.dump(sao, os.path.join(NOP, "mo_hinh", "doan_sao_tiki.joblib"), compress=3)

g = pd.read_csv(os.path.join(DU_AN, "data", "ghep_hoc", "ket_qua_goi", "ket_qua_tung_review.csv"), low_memory=False)
g = g[g.la_mau.astype(str) == "True"].reset_index(drop=True)
X = bang_so_do(g, *tinh(g, sao))
n = pd.read_csv(os.path.join(DU_AN, "data", "can_dich", "hollenbeck_mau_A_day_du.csv"), low_memory=False,
                usecols=["review_id", "fake_review_product", "reviewer_labeled_fake", "reviewer_labeled_honest"])
n = g[["review_id", "product_id"]].merge(n, on="review_id", validate="1:1")
sp = n.groupby("product_id").fake_review_product.first()
rng, phan = np.random.default_rng(42), {}
for nhan in (True, False):                                 # chia 60/20/20 theo sản phẩm, phân tầng theo nhãn sản phẩm
    a = np.array(sorted(sp[sp == nhan].index))
    rng.shuffle(a)
    k1, k2 = int(.6 * len(a)), int(.8 * len(a))
    phan.update({x: "train" for x in a[:k1]} | {x: "val" for x in a[k1:k2]} | {x: "test" for x in a[k2:]})
gia, that = n.reviewer_labeled_fake.eq(1), n.reviewer_labeled_honest.eq(1)
X.insert(0, "review_id", n.review_id)
X.insert(1, "product_id", n.product_id)
X["phan"] = n.product_id.map(phan)
X["nhan"] = np.where(gia & ~that, 1, np.where(that & ~gia, 0, -1))
X["san_pham_mua_gia"] = n.fake_review_product
X.to_parquet(os.path.join(NOP, "du_lieu", "so_do_hollenbeck.parquet"), index=False)
print(len(X), X.phan.value_counts().to_dict(), X.nhan.value_counts().to_dict())
