"""Test khung quyet dinh hoc duoc (bao_cao/PLAN_quyet_dinh_hoc.md). Chi dung du lieu gia."""
import os
import sys

import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon")]
from quyet_dinh_hoc import COT_VAO, cham, chia_theo_nguoi, hoc, ma_tran, nap, luu  # noqa: E402

CO_CO = ("rat_nghi", "can_xem", "nghi_viet_kheo", "review_xau")


def _gia(n_user=600, hat=0):
    """Nguoi 'gia' viet moi review trong 1 ngay; nhan phu thuoc cung_1_ngay (co nhieu)."""
    rng = np.random.default_rng(hat)
    so = rng.integers(1, 6, n_user)
    uid = np.repeat([f"u{i}" for i in range(n_user)], so)
    gia_u = rng.random(n_user) < 0.2
    g = np.repeat(gia_u, so)
    n = len(uid)
    df = pd.DataFrame({
        "user_id": uid,
        "p_spam_quyet_dinh": rng.random(n),
        "xh_T_burst": np.where(np.repeat(so, so) >= 5, rng.random(n), np.nan),
        "xh_T_demoter": rng.random(n),
        "T_burst_xep_hang": np.where(np.repeat(so, so) >= 5, rng.random(n), np.nan),
        "cung_1_ngay": np.where(g, rng.random(n) < 0.9, rng.random(n) < 0.1),
        "khoang_ngan": rng.random(n) < 0.1,
        "chep_noi_dung": rng.random(n) < 0.05,
        "cau_ket": rng.random(n) < 0.05,
        "sp_bung_no_tk_moi": rng.random(n) < 0.05,
        "so_review_file": np.repeat(so, so),
        "muc": rng.choice(["binh_thuong", "can_xem", "chua_du_du_lieu", "rat_nghi"], n),
    })
    df["nhan"] = g.astype(int)
    return df


def test_ma_tran_cot_co_dinh():
    df = _gia(50).drop(columns=["khoang_ngan"])
    df["cung_1_ngay"] = df["cung_1_ngay"].astype(object)   # csv doc lai: co the co o trong
    df.loc[0, "cung_1_ngay"] = np.nan
    X = ma_tran(df)
    assert list(X.columns) == COT_VAO and len(X) == len(df)
    assert (X["khoang_ngan"] == 0).all()                 # cot thieu -> 0 (False)
    assert X["chua_du"].tolist() == df["T_burst_xep_hang"].isna().astype(float).tolist()
    assert np.allclose(X["log_so_review"], np.log1p(df["so_review_file"]))


def test_hoc_tach_theo_nguoi():
    df = _gia()
    t = chia_theo_nguoi(df["user_id"])
    assert (pd.DataFrame({"u": df.user_id, "t": t}).groupby("u").t.nunique() == 1).all()
    m = hoc(df, df["nhan"])
    for k in ("lr", "xgb"):
        assert set(m["bao_cao"][k]) >= {"tham_so", "nguong", "val", "test"}
    # nguong chi tu val: doi nhan test khong doi nguong
    df2 = df.copy()
    df2.loc[t == "test", "nhan"] = 1 - df2.loc[t == "test", "nhan"]
    m2 = hoc(df2, df2["nhan"])
    assert m["nguong"] == m2["nguong"]


def test_hoc_bat_duoc_tin_hieu():
    df = _gia()
    m = hoc(df, df["nhan"])
    nen = m["bao_cao"]["ti_le_nen_test"]
    for k in ("lr", "xgb"):
        assert m["bao_cao"][k]["test"]["pr_auc"] > nen + 0.2


def test_cham_va_luu(tmp_path):
    df = _gia()
    m = hoc(df, df["nhan"])
    p = tmp_path / "m.joblib"
    luu(m, str(p))
    a, b = cham(df, m), cham(df, nap(str(p)))
    assert list(a.columns) == ["diem_lr", "diem_xgb", "co_lr", "co_xgb"]
    assert np.allclose(a.diem_lr, b.diem_lr) and np.allclose(a.diem_xgb, b.diem_xgb)
    assert (a.co_xgb == (a.diem_xgb >= m["nguong"]["xgb"])).all()


def test_chay_khong_model(tmp_path):
    from chay_ket_hop import ap_quyet_dinh_hoc
    df = _gia(100)
    ra = ap_quyet_dinh_hoc(df.copy(), str(tmp_path / "khong_co.joblib"))
    assert (ra["nguon_quyet_dinh"] == "bang_tay").all()
    assert (ra["co_gui_di"] == ra["muc"].isin(CO_CO)).all()
    assert "diem_xgb" not in ra


def test_chay_co_model(tmp_path):
    from chay_ket_hop import ap_quyet_dinh_hoc
    df = _gia()
    p = tmp_path / "m.joblib"
    luu(hoc(df, df["nhan"]), str(p))
    ra = ap_quyet_dinh_hoc(df.assign(ly_do="x"), str(p))
    assert {"diem_lr", "diem_xgb", "co_lr", "co_xgb"} <= set(ra.columns)
    assert (ra["nguon_quyet_dinh"] == "xgb").all()
    assert (ra["co_gui_di"] == ra["co_xgb"]).all()
    assert ra["ly_do"].str.contains("XGB").all()
