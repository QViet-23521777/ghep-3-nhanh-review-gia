import os, sys
import pandas as pd
import pytest
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon")]
import ket_hop_3_tang as kh
from ket_hop_3_tang import quyet_dinh
from tin_hieu_nhom import cau_ket, chep_noi_dung


@pytest.fixture(autouse=True)
def mac_dinh():
    cu = (kh.TIN_HIEU_YEU_LA_QUYET_DINH, kh.TIN_HIEU_YEU_NANG_MUC, dict(kh.TIN_HIEU_NHOM_QUYET_DINH))
    yield
    kh.TIN_HIEU_YEU_LA_QUYET_DINH, kh.TIN_HIEU_YEU_NANG_MUC, kh.TIN_HIEU_NHOM_QUYET_DINH = cu


def test_tin_hieu_yeu_khong_tu_day_muc_nhung_van_ghi_ly_do():
    kh.TIN_HIEU_YEU_LA_QUYET_DINH = False
    r = quyet_dinh(0.1, "chua_du_du_lieu", sp_bung_no=True, verified=False, so_review=1)
    assert r["muc"] == "chua_du_du_lieu"
    assert "chua mua hang" in r["ly_do"] and "bung no" in r["ly_do"]


def test_cach_cu_dem_tin_hieu_yeu():
    kh.TIN_HIEU_YEU_LA_QUYET_DINH = True
    assert quyet_dinh(0.1, "chua_du_du_lieu", sp_bung_no=True, verified=False, so_review=1)["muc"] == "rat_nghi"


def test_trung_gian_chi_nang_khi_co_tin_hieu_manh():
    kh.TIN_HIEU_YEU_LA_QUYET_DINH = False
    kh.TIN_HIEU_YEU_NANG_MUC = True
    assert quyet_dinh(0.9, "chua_du_du_lieu", verified=False, so_review=1)["muc"] == "rat_nghi"
    assert quyet_dinh(0.1, "chua_du_du_lieu", verified=False, so_review=1)["muc"] == "chua_du_du_lieu"
    kh.TIN_HIEU_YEU_NANG_MUC = False
    assert quyet_dinh(0.9, "chua_du_du_lieu", verified=False, so_review=1)["muc"] == "can_xem"


def test_tin_hieu_nhom_chi_tinh_khi_bat():
    kh.TIN_HIEU_NHOM_QUYET_DINH = {"chep_noi_dung": False, "cau_ket": False}
    r = quyet_dinh(0.9, "chua_du_du_lieu", chep_noi_dung=True, so_review=1)
    assert r["muc"] == "can_xem" and "tai khoan khac" in r["ly_do"]
    kh.TIN_HIEU_NHOM_QUYET_DINH = {"chep_noi_dung": True, "cau_ket": False}
    assert quyet_dinh(0.9, "chua_du_du_lieu", chep_noi_dung=True, so_review=1)["muc"] == "rat_nghi"


def test_nguoi_du_review_khong_doi():
    assert quyet_dinh(0.1, "binh_thuong", sp_bung_no=True, verified=False, chep_noi_dung=True)["muc"] == "binh_thuong"


def test_chep_noi_dung_giua_tai_khoan_khac():
    t = "san pham dung rat tot giao hang nhanh dong goi can than se ung ho shop lan sau"
    r = chep_noi_dung(["a", "b", "c", "c"], [t, t + " nhe", "ao dep vai mat mac rat thoai mai mau giong hinh", "ao dep vai mat mac rat thoai mai mau giong hinh"])
    assert r.to_dict() == {"a": True, "b": True, "c": False}     # c chi trung voi chinh minh


def test_cau_ket_3_san_pham_trong_3_ngay():
    u = ["a", "b"] * 3 + ["c"]
    p = ["p1", "p1", "p2", "p2", "p3", "p3", "p3"]
    t = ["2026-01-01", "2026-01-02", "2026-02-01", "2026-02-03", "2026-03-01", "2026-03-01", "2026-06-01"]
    assert cau_ket(u, p, t).to_dict() == {"a": True, "b": True, "c": False}


def test_khen_khong_con_theo_doi_va_canh_bao_da_mua(capsys):
    import chay_ket_hop as ck
    assert ck.KHEN_THEO_DOI is False
    assert ck.CHI_SO["T_promoter"]["vai_tro"] == "bao_cao"
    assert ck.canh_bao_da_mua(pd.DataFrame({"da_mua": [True] * 200}))
    assert not ck.canh_bao_da_mua(pd.DataFrame({"da_mua": [True] * 90 + [False] * 10}))


def test_chep_noi_dung_khi_nen_co_nhieu_cum_pho_bien():
    # v8 T5: nen 300 review dung chung cum 'san pham rat tot giao hang nhanh' -> ban cu bo sot ban chep
    nen = [f"san pham rat tot giao hang nhanh dong goi can than so {i} mau {i % 7}" for i in range(300)]
    chep = "san pham rat tot giao hang nhanh dong goi can than dung on ap ung nhu cau"
    gan = chep + " nhe"
    u = [f"n{i}" for i in range(300)] + ["x", "y", "z"]
    r = chep_noi_dung(u, nen + [chep, chep, gan])
    assert r["x"] and r["y"] and r["z"]
    assert not r[[f"n{i}" for i in range(300)]].any()


def test_v9_hai_vung_va_cong_tac():
    assert kh.vung_dong_dap(0.97) == "top_5" and kh.vung_dong_dap(0.92) == "top_5_10"
    assert kh.vung_dong_dap(0.5) == "" and kh.vung_dong_dap(float("nan")) == ""
    assert kh.trang_thai_hanh_vi(0.92) == "bat_thuong"            # mac dinh: vung 10 giong vung 5
    cu = kh.VUNG_10_GIONG_VUNG_5
    try:
        kh.VUNG_10_GIONG_VUNG_5 = False
        assert kh.trang_thai_hanh_vi(0.92) == "nghi_nhe" and kh.trang_thai_hanh_vi(0.97) == "bat_thuong"
        assert quyet_dinh(0.1, "nghi_nhe")["muc"] == "kiem_tra_lai"
        assert quyet_dinh(0.9, "nghi_nhe")["muc"] == "review_xau"
    finally:
        kh.VUNG_10_GIONG_VUNG_5 = cu


def test_v9_danh_gia_kiem_duyet(tmp_path):
    from danh_gia_kiem_duyet import main as dg, wilson
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    rows = ([{"vung_dong_dap": "top_5", "muc": "nghi_viet_kheo", "kiem_duyet_ket_luan": "dung"}] * 40
            + [{"vung_dong_dap": "top_5", "muc": "nghi_viet_kheo", "kiem_duyet_ket_luan": "sai"}] * 20
            + [{"vung_dong_dap": "top_5_10", "muc": "nghi_viet_kheo", "kiem_duyet_ket_luan": "sai"}] * 80
            + [{"vung_dong_dap": "", "muc": "binh_thuong", "kiem_duyet_ket_luan": ""}] * 5)
    f = tmp_path / "kq.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    _, _, dx = dg(str(f))
    assert dx.startswith("bo vung 10")
    pd.DataFrame(rows[:50] + rows[60:90]).to_csv(f, index=False)
    assert dg(str(f))[2].startswith("chua du nhan")
