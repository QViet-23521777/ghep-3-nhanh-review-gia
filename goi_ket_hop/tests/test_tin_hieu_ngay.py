import os, sys
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon")]
from tin_hieu_ngay import cung_1_ngay_lich, MUC_CUNG_1_NGAY, muc_cho
from ket_hop_3_tang import quyet_dinh


def test_gom_theo_ngay_lich_co_gio():
    u = ["A", "A", "B", "B", "C"]
    t = ["2026-05-10 23:50", "2026-05-11 00:10", "2026-05-10 00:10", "2026-05-10 23:50", "2026-05-10 08:00"]
    assert cung_1_ngay_lich(u, t).to_dict() == {"A": False, "B": True, "C": False}   # C 1 review -> khong co


def test_muc_theo_ket_qua_nua_B():
    assert MUC_CUNG_1_NGAY == {"2": "can_xem", "3": "rat_nghi", "4": "rat_nghi", "5+": "rat_nghi"}
    assert muc_cho(1) is None and muc_cho(2) == "can_xem" and muc_cho(4) == "rat_nghi" and muc_cho(30) == "rat_nghi"


def test_khong_cung_ngay_thi_quyet_dinh_nhu_cu():
    for p, hv in ((0.1, "chua_du_du_lieu"), (0.9, "binh_thuong"), (0.1, "bat_thuong")):
        assert quyet_dinh(p, hv) == quyet_dinh(p, hv, cung_1_ngay=False, so_review=3)


def test_nguoi_2_review_cung_ngay_chi_can_xem():
    assert quyet_dinh(0.1, "chua_du_du_lieu", cung_1_ngay=True, so_review=2)["muc"] == "can_xem"
    assert quyet_dinh(0.9, "chua_du_du_lieu", cung_1_ngay=True, so_review=2)["muc"] == "can_xem"


def test_nguoi_3_4_review_cung_ngay_la_mot_tin_hieu():
    r = quyet_dinh(0.1, "chua_du_du_lieu", cung_1_ngay=True, so_review=3)
    assert r["muc"] == "can_xem" and "moi review trong 1 ngay" in r["ly_do"]
    assert quyet_dinh(0.9, "chua_du_du_lieu", cung_1_ngay=True, so_review=3)["muc"] == "rat_nghi"


def test_nguoi_5_review_cung_ngay_nang_muc():
    assert quyet_dinh(0.9, "binh_thuong", cung_1_ngay=True, so_review=6)["muc"] == "rat_nghi"
    r = quyet_dinh(0.1, "binh_thuong", cung_1_ngay=True, so_review=6)
    assert r["muc"] == "nghi_viet_kheo" and "uu tien" in r["hanh_dong"]
