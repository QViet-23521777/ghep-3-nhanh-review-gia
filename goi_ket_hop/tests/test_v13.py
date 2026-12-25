# -*- coding: utf-8 -*-
"""v13: cong tac DUNG_E1A. Mac dinh tat; bat thi ra cung so voi code/burst_v5.py ban E1a va khong dung B_gap_cv."""
import os
import sys

import numpy as np
import pandas as pd

GOC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon"), os.path.join(GOC, "..", "code")]
import chay_ket_hop as ck  # noqa: E402


def _dt():
    return pd.DataFrame({"B_burst_2day_ti_le": [0.1, 0.4, 1.0, np.nan], "B_burst_7day_ti_le": [0.2, 0.6, 1.0, 0.5],
                         "B_gap_cv": [0.5, 1.5, 0.0, 2.0], "B_longest_gap": [30.0, 90.0, 0.5, 40.0]})


def test_mac_dinh_tat():
    assert ck.DUNG_E1A is False


def test_bat_e1a_khong_dung_gap_cv(monkeypatch):
    monkeypatch.setattr(ck, "DUNG_E1A", True)
    d = _dt()
    a = ck.xep_hang_chi_so(d, np.load(ck.THAM_CHIEU), "T_burst")
    d["B_gap_cv"] = 99.0
    assert np.array_equal(a, ck.xep_hang_chi_so(d, np.load(ck.THAM_CHIEU), "T_burst"))


def test_tat_e1a_van_dung_gap_cv():
    d = _dt()
    a = ck.xep_hang_chi_so(d, np.load(ck.THAM_CHIEU), "T_burst")
    d["B_gap_cv"] = 99.0
    assert not np.array_equal(a, ck.xep_hang_chi_so(d, np.load(ck.THAM_CHIEU), "T_burst"))



# ---------- moc theo nhom (v13 muc 7.3) ----------
def test_moc_theo_nhom_mac_dinh_tat():
    import ket_hop_3_tang as kh
    assert kh.MOC_THEO_NHOM is False
    assert kh.trang_thai_hanh_vi(0.92, 12) == kh.trang_thai_hanh_vi(0.92) == "bat_thuong"


def test_moc_theo_nhom_bat(monkeypatch):
    import ket_hop_3_tang as kh
    monkeypatch.setattr(kh, "MOC_THEO_NHOM", True)
    assert kh.trang_thai_hanh_vi(0.92, 12) == "binh_thuong"     # >= 10 review: can 0,95
    assert kh.trang_thai_hanh_vi(0.96, 12) == "bat_thuong"
    assert kh.trang_thai_hanh_vi(0.92, 7) == "bat_thuong"       # 5-9 review: giu 0,90
    assert kh.trang_thai_hanh_vi(0.92) == "bat_thuong"          # khong biet so review: nhu cu
    assert kh.trang_thai_hanh_vi(float("nan"), 12) == "chua_du_du_lieu"


# ---------- v13 vong 2: E1b bu, kiem_tra_sau, mang SP ----------



def test_kiem_tra_sau():
    ks = ck.ap_dung_kiem_tra_sau(["binh_thuong", "binh_thuong", "rat_nghi", "binh_thuong", "binh_thuong"],
                                 [0.97, 0.97, 0.99, np.nan, 0.90], [6, 3, 6, 6, 6])
    assert ks.tolist() == [True, False, False, False, False]


def test_mang_tuong_doi():
    from tin_hieu_mang import SO_SP_TOI_THIEU, co_mang_tuong_doi, degree_san_pham
    assert degree_san_pham(["a", "b", "b", "c"], ["u1", "u1", "u2", "u2"]).to_dict() == {"a": 1, "b": 2, "c": 1}
    assert not co_mang_tuong_doi(["a", "b"], ["u1", "u1"]).any()      # it SP: khong co
    rng = np.random.default_rng(0)
    sp = [f"p{i}" for i in rng.integers(0, 300, 3000)]
    u = [f"u{i}" for i in rng.integers(0, 800, 3000)]
    co = co_mang_tuong_doi(sp, u)
    assert len(co) >= SO_SP_TOI_THIEU and 0.03 < co.mean() < 0.13


def test_bang_theo_san_pham():
    df = pd.DataFrame({"product_id": ["p1", "p1", "p2", "p3"], "user_id": ["u1", "u2", "u1", "u2"],
                       "muc": ["rat_nghi", "binh_thuong", "binh_thuong", "can_xem"],
                       "sp_bung_no_tk_moi": [True, np.nan, False, False], "sp_mang_nhieu_nguoi_chung": [False] * 4})
    sp = ck.bang_theo_san_pham(df).set_index("product_id")
    assert sp.loc["p1", "so_review"] == 2 and sp.loc["p1", "so_review_gui_di"] == 1 and sp.loc["p1", "sp_bung_no_tk_moi"]
    assert sp.loc["p1", "mang_degree"] == 2 and sp.loc["p2", "mang_degree"] == 1


# ---------- v13c: som + cuc doan + lech ----------
def test_som_cuc_doan_lech():
    from tin_hieu_som import som_cuc_doan_lech
    tg = ["2024-01-01", "2024-01-05", "2024-01-09", "2024-02-01", "2024-03-01", "2025-06-01", "2024-01-01"]
    co = som_cuc_doan_lech(["p"] * 6 + ["q"], tg, [5, 5, 5, 5, 1, 1, 1])
    # 5 sao: trung binh cac review khac 3,4 -> |5 - 3,4| / 4 = 0,4, khong lech
    # r5: som, 1 sao, |1 - 4,2| / 4 = 0,8 > 0,63 ; r6: lech nhung qua 213 ngay ; q: khong co review khac
    assert co.tolist() == [False, False, False, False, True, False, False]


def test_ap_dung_som_cuc_doan():
    assert ck.SOM_CUC_DOAN_KIEM_TRA_SAU is True
    ra = ck.ap_dung_som_cuc_doan(["chua_du_du_lieu", "binh_thuong", "rat_nghi", "chua_du_du_lieu"], [1, 1, 1, 2],
                                 [True, True, True, True])
    assert ra.tolist() == [True, True, False, False]
