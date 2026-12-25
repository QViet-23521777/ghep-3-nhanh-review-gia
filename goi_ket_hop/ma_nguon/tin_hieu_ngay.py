# -*- coding: utf-8 -*-
"""Tin hieu 'moi review trong 1 ngay lich' (BST toi da; Mukherjee KDD'13, Rayana KDD'15).
Kiem tren nua B YelpZip (data/yelpzip/nguong/v5/e2b.json): can duoi lift 1,51 (2 review), 2,28 (3), 3,26 (4),
4,46 (5-9), 6,92 (>= 10). Muc: can duoi >= 2 -> "rat_nghi"; 1 < can duoi < 2 -> "can_xem"."""
import pandas as pd

MUC_CUNG_1_NGAY = {"2": "can_xem", "3": "rat_nghi", "4": "rat_nghi", "5+": "rat_nghi"}


def cung_1_ngay_lich(user_id, thoi_gian):
    """True khi user co >= 2 review trong file va tat ca cung mot ngay lich (gom theo ngay, bo gio)."""
    d = pd.DataFrame({"u": list(user_id), "ngay": pd.to_datetime(pd.Series(list(thoi_gian))).dt.normalize()})
    g = d.groupby("u").ngay
    return (g.nunique() == 1) & (g.size() >= 2)


def muc_cho(so_review):
    if so_review is None or so_review < 2:
        return None
    return MUC_CUNG_1_NGAY["5+" if so_review >= 5 else str(int(so_review))]
