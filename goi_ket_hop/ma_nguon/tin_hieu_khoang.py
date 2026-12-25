# -*- coding: utf-8 -*-
"""Tin hieu 'khoang hoat dong ngan' (E12; diem BST tau = 903 ngay, Mukherjee KDD'13 / Rayana KDD'15, tau lay tu
YelpZip). Co top x % trong nhom (x chon tren nua A, e11.json) doi thanh moc ngay tuyet doi tren nua A
(code/v5_e12_nguong_ngay.py -> e12_moc_ngay.json). Nua B: can duoi lift 2,65 (4 review), 3,85 (5-9), 6,21 (>= 10).
Nhom 2-3 review khong co moc: nhom 2 khong gan co, nhom 3 moc = 0 ngay trung dung co 'cung 1 ngay'."""
import math

import pandas as pd

MOC_KHOANG_NGAY = {"4": 13, "5-9": 29, "10+": 130}
# Khoang hoat dong bi chan boi do dai file: file ngan thi ai nhieu review cung 'khoang ngan' (file 90 ngay: 100 % user
# >= 10 review bi gan co). v5c R6 (data/yelpzip/nguong/v5/v5c_r6.json): cat YelpZip thanh cua so L ngay, L nho nhat
# cho can duoi lift > 1 o ca 3 nhom tren nua A va B 2013-2014 va B 2010-2012 la 365 (truoc do dat tam 903 = tau).
NGAY_TOI_THIEU_KHOANG = 365


def khoang_hoat_dong_lich(user_id, thoi_gian):
    """So ngay lich giua review dau va review cuoi cua moi user (bo gio)."""
    d = pd.DataFrame({"u": list(user_id), "ngay": pd.to_datetime(pd.Series(list(thoi_gian))).dt.normalize()})
    g = d.groupby("u").ngay
    return (g.max() - g.min()).dt.days


def khoang_ngan(khoang, so_review):
    if so_review is None or so_review < 4 or khoang is None or math.isnan(float(khoang)):
        return False
    nhom = "10+" if so_review >= 10 else "5-9" if so_review >= 5 else "4"
    return float(khoang) <= MOC_KHOANG_NGAY[nhom]
