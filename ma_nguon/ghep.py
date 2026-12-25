# -*- coding: utf-8 -*-
"""Ghép ba nhánh: mỗi review thành một dòng 31 số đo, rồi Logistic Regression cho ra điểm nghi 0-1."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COT = {
    "sao": ["rating"],
    "comment": ["p_lop_0", "p_lop_1", "p_lop_2", "p_lop_3", "sao_nd", "lech_sao_tuyet_doi", "chung_chung",
                "co_lech_sao", "co_khen_lo", "co_che_lech", "co_khen_lap"],
    "hoat_dong": ["xh_T_burst", "xh_T_promoter", "xh_T_demoter", "xh_T_unverified", "xh_T_variant_spam", "chua_du",
                  "cung_1_ngay", "khoang_ngan", "cau_ket", "chep_noi_dung", "log_so_review", "sp_bung_no_tk_moi"],
    "san_pham": ["chenh", "ci_thap", "ti_le_co", "ti_le_chung_chung", "ti_le_khen_lap", "log_so_comment", "muc_nghi"],
}
TAT_CA = [c for nhom in COT.values() for c in nhom]


def _co(s):
    return s.astype(str).str.lower().eq("true").astype(float)


def bang_so_do(review, so_do_comment, so_do_san_pham):
    """review: kết quả từng review của goi_ket_hop. Trả về bảng 31 cột, cùng thứ tự dòng với review."""
    d = review.merge(so_do_comment, on="review_id", how="left", validate="1:1").merge(
        so_do_san_pham, on="product_id", how="left")
    X = pd.DataFrame(index=d.index)
    X["rating"] = d.rating.astype(float)
    co_chu = d.ten_lop.ne("khong_co_text")
    for k in range(4):
        X[f"p_lop_{k}"] = d[f"p_lop_{k}"].where(co_chu)
    X["sao_nd"] = d.sao_nd
    X["lech_sao_tuyet_doi"] = (d.rating - d.sao_nd).abs()
    for k in ["chung_chung", "co_lech_sao", "co_khen_lo", "co_che_lech", "co_khen_lap"]:
        X[k] = _co(d[k]).where(d.sao_nd.notna())
    for k in ["xh_T_burst", "xh_T_promoter", "xh_T_demoter", "xh_T_unverified", "xh_T_variant_spam"]:
        X[k] = pd.to_numeric(d[k], errors="coerce")
    X["chua_du"] = X.xh_T_burst.isna().astype(float)      # người viết có < 5 review: chưa đủ dữ liệu hoạt động
    for k in ["cung_1_ngay", "khoang_ngan", "cau_ket", "chep_noi_dung", "sp_bung_no_tk_moi"]:
        X[k] = _co(d[k])
    X["log_so_review"] = np.log1p(d.so_review_file.astype(float))
    for k in ["chenh", "ci_thap", "ti_le_co", "ti_le_chung_chung", "ti_le_khen_lap", "muc_nghi"]:
        X[k] = d[k].astype(float)
    X["log_so_comment"] = np.log1p(d.so_comment.astype(float))
    return X[TAT_CA]


def tao_lr(C):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                         StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
