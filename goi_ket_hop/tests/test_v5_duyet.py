"""Hang so v5 da duoc duyet: T_burst E1b, NGAY_TOI_THIEU_BUNG_NO = 270, co 'khoang hoat dong ngan' (E12)."""
import os, sys
import numpy as np
import pandas as pd
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon")]
from chay_ket_hop import tat_bung_no_file_ngan, xep_hang_chi_so, THAM_CHIEU, NGAY_TOI_THIEU_BUNG_NO
from tin_hieu_khoang import khoang_hoat_dong_lich, khoang_ngan, MOC_KHOANG_NGAY, NGAY_TOI_THIEU_KHOANG
from ket_hop_3_tang import quyet_dinh


def test_bung_no_can_file_270_ngay():
    assert NGAY_TOI_THIEU_BUNG_NO == 270
    for ngay, con in ((200, False), (300, True)):
        sp = pd.DataFrame({"bung_no_tk_moi": [True]})
        tat_bung_no_file_ngan(sp, pd.Series(["2024-01-01", (pd.Timestamp("2024-01-01") + pd.Timedelta(days=ngay)).strftime("%Y-%m-%d")]))
        assert bool(sp.bung_no_tk_moi.iloc[0]) is con


def _dt(longest_gap):
    return pd.DataFrame({"B_burst_2day_ti_le": [0.0], "B_burst_7day_ti_le": [0.0], "B_gap_cv": [0.0],
                         "B_longest_gap": [longest_gap]})


def test_e1b_moi_khoang_duoi_1_ngay_thi_do_that_thuong_hang_cao():
    tc = np.load(THAM_CHIEU)
    cung_ngay, rai = xep_hang_chi_so(_dt(0.5), tc, "T_burst")[0], xep_hang_chi_so(_dt(5.0), tc, "T_burst")[0]
    assert cung_ngay > rai


def test_khoang_hoat_dong_theo_ngay_lich():
    u = ["A", "A", "A", "B", "B"]
    t = ["2026-01-01 23:00", "2026-01-05 01:00", "2026-01-03 08:00", "2026-01-01 08:00", "2026-03-01 08:00"]
    assert khoang_hoat_dong_lich(u, t).to_dict() == {"A": 4, "B": 59}


def test_moc_khoang_theo_nhom_tu_nua_A():
    assert MOC_KHOANG_NGAY == {"4": 13, "5-9": 29, "10+": 130} and NGAY_TOI_THIEU_KHOANG == 365
    assert not khoang_ngan(0, 3)            # 2-3 review: trung co cung 1 ngay, khong them
    assert khoang_ngan(13, 4) and not khoang_ngan(14, 4)
    assert khoang_ngan(29, 9) and not khoang_ngan(30, 5)
    assert khoang_ngan(130, 10) and not khoang_ngan(131, 40)
    assert not khoang_ngan(np.nan, 10)


def test_khoang_ngan_nang_muc_giong_cung_1_ngay():
    assert quyet_dinh(0.1, "binh_thuong", khoang_ngan=True)["muc"] == "nghi_viet_kheo"
    assert "uu tien" in quyet_dinh(0.1, "binh_thuong", khoang_ngan=True)["hanh_dong"]
    assert quyet_dinh(0.9, "binh_thuong", khoang_ngan=True)["muc"] == "rat_nghi"
    r = quyet_dinh(0.1, "chua_du_du_lieu", khoang_ngan=True)
    assert r["muc"] == "can_xem" and "hoat dong ngan" in r["ly_do"]
    assert quyet_dinh(0.9, "chua_du_du_lieu", khoang_ngan=True)["muc"] == "rat_nghi"
    # cung 1 ngay va khoang ngan la mot tin hieu (cung do do thoi gian), khong cong 2 lan
    assert quyet_dinh(0.1, "chua_du_du_lieu", cung_1_ngay=True, so_review=4, khoang_ngan=True)["muc"] == "can_xem"
