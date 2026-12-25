# -*- coding: utf-8 -*-
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, "ma_nguon"))
from ghep import TAT_CA  # noqa: E402
from san_pham_text import tinh  # noqa: E402


class SaoGia:
    """Thay mô hình đoán sao: chữ có 'xấu' -> 1 sao, còn lại 5 sao."""

    def doan(self, c):
        return np.where(c.str.contains("xấu"), 1.0, 5.0)


def _bang(comment, sao):
    return pd.DataFrame({"review_id": [f"r{i}" for i in range(len(sao))], "product_id": "A", "rating": sao,
                         "comment": comment, "ten_lop": "khong_spam", "chep_noi_dung": False})


def test_31_so_do():
    assert len(TAT_CA) == len(set(TAT_CA)) == 31


def test_san_pham_khen_so_sai_bi_nghi():
    che = "xấu vải mỏng đường may lệch mặc hai hôm đã bung chỉ ở vai áo"
    _, p = tinh(_bang(["ok"] * 20 + [che] * 10, [5.0] * 20 + [1.0] * 10), SaoGia())
    assert p.chenh[0] > 0.5 and p.muc_nghi[0] == 2


def test_san_pham_khen_cu_the_khong_bi_nghi():
    khen = "vải dày dặn đường may chắc chắn giặt năm lần vẫn giữ nguyên màu áo"
    _, p = tinh(_bang([khen] * 30, [5.0] * 30), SaoGia())
    assert abs(p.chenh[0]) < 1e-9 and p.muc_nghi[0] == 0


def test_model_luu_dung_ket_qua_bao_cao():
    d = pd.read_parquet(os.path.join(GOC, "du_lieu", "so_do_hollenbeck.parquet"))
    te = d[(d.phan == "test") & (d.nhan >= 0)]
    g = joblib.load(os.path.join(GOC, "mo_hinh", "ghep_lr.joblib"))
    ap = average_precision_score(te.nhan, g["model"].predict_proba(te[g["cot"]])[:, 1])
    assert len(te) == 1622 and abs(ap - 0.936) < 0.001


def test_khong_trung_san_pham_giua_cac_phan():
    d = pd.read_parquet(os.path.join(GOC, "du_lieu", "so_do_hollenbeck.parquet"))
    assert d.groupby("product_id").phan.nunique().max() == 1
