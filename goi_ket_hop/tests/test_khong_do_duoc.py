import os, sys
import pandas as pd
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GOC)
from chay_ket_hop import danh_dau_khong_do_duoc


def _hv():
    return pd.DataFrame({"user_id": ["A", "B"], "xh_T_unverified": [0.1, 0.2], "xh_T_variant_spam": [0.3, 0.4]})


def test_thieu_cot_da_mua_thi_chua_mua_la_nan():
    df = pd.DataFrame({"user_id": ["A", "B"], "product_id": ["p1", "p2"]})
    hv, tb = danh_dau_khong_do_duoc(_hv(), df)
    assert hv.xh_T_unverified.isna().all() and any("da_mua" in t for t in tb)


def test_co_cot_da_mua_thi_giu_nguyen():
    df = pd.DataFrame({"user_id": ["A", "B"], "product_id": ["p1", "p2"], "da_mua": [True, False]})
    hv, _ = danh_dau_khong_do_duoc(_hv(), df)
    assert hv.xh_T_unverified.tolist() == [0.1, 0.2]


def test_khong_ai_review_lap_san_pham_thi_bien_the_la_nan():
    df = pd.DataFrame({"user_id": ["A", "A", "B"], "product_id": ["p1", "p2", "p1"], "da_mua": True})
    hv, tb = danh_dau_khong_do_duoc(_hv(), df)
    assert hv.xh_T_variant_spam.isna().all() and any("bien the" in t for t in tb)


def test_co_review_lap_thi_giu_bien_the():
    df = pd.DataFrame({"user_id": ["A", "A", "B"], "product_id": ["p1", "p1", "p2"], "da_mua": True})
    hv, _ = danh_dau_khong_do_duoc(_hv(), df)
    assert hv.xh_T_variant_spam.tolist() == [0.3, 0.4]
