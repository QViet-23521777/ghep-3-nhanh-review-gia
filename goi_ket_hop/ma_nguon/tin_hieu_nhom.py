# -*- coding: utf-8 -*-
"""Tin hieu nhom cho nguoi it review (v7; dinh nghia giong code/tin_hieu_moi.py cua v5, kiem tren YelpZip):
- chep_noi_dung: user co >= 1 review gan giong (Jaccard cum 3 tu >= 0,8; review >= 8 tu) review cua TAI KHOAN KHAC.
  v5 dung MinHash-LSH (uoc luong); o day tinh Jaccard chinh xac, loc cap bang prefix filter (v11, YelpZip 608 nghin review
  khoang 3 phut), khong can them thu vien. Text lap mau rat nang (moi cau ghep tu mot bo cum nho) thi cham di nhieu.
- cau_ket: user cung review >= 3 SP voi MOT nguoi khac, moi lan cach nhau <= 3 ngay (Mukherjee va cs. WWW 2012);
  cua so qua dong (> 50 review quanh 1 review, vd SP hot) bi bo qua."""
import re
from collections import defaultdict

import numpy as np
import pandas as pd

_TU = re.compile(r"\w+", re.UNICODE)
MS_NGAY = 86_400_000


def bo_shingle(text, k=3):
    tu = _TU.findall(str(text).lower())
    if len(tu) < k:
        return {" ".join(tu)} if tu else set()
    return {" ".join(tu[i:i + k]) for i in range(len(tu) - k + 1)}


def _ma_hoa_cum(text, min_tu):
    """Moi review >= min_tu tu -> tap cum 3 tu da ma hoa thanh so nguyen. Hash cum (khong giu chuoi) de RAM thap.
    Tra ve (chi so review, cac cum noi lien, so cum cua tung review)."""
    vi_tri, cum, so = [], [], []
    for i, t in enumerate(text):
        tu = _TU.findall(str(t).lower())
        if len(tu) < min_tu:
            continue
        s = {hash((tu[k], tu[k + 1], tu[k + 2])) for k in range(len(tu) - 2)}
        vi_tri.append(i)
        cum.extend(s)
        so.append(len(s))
    return np.array(vi_tri, dtype=np.int64), np.array(cum, dtype=np.int64), np.array(so, dtype=np.int64)


def chep_noi_dung(user_id, text, nguong=0.8, min_tu=8):
    """Series user_id -> True neu user co review gan giong review cua tai khoan khac.
    v11: prefix filter (AllPairs, Bayardo va cs. WWW 2007). Cum sap theo do hiem; 2 review Jaccard >= nguong thi phai chung
    >= 1 cum trong |s| - ceil(nguong * |s|) + 1 cum hiem nhat. Chi cac cap do moi tinh Jaccard, nen ket qua van chinh xac."""
    uid = np.asarray(list(user_id), dtype=object)
    text = list(text)
    ma_u = pd.factorize(pd.Series(uid).astype(str))[0]
    trung = np.zeros(len(text), bool)
    vi_tri, cum, so = _ma_hoa_cum(text, min_tu)
    if len(vi_tri):
        # hang cum theo tan so tang dan: cum chi xuat hien 1 lan khong the tao cap nao
        duy_nhat, inv, dem = np.unique(cum, return_inverse=True, return_counts=True)
        del cum, duy_nhat
        hang = np.empty(len(dem), dtype=np.int32)
        hang[np.argsort(dem, kind="stable")] = np.arange(len(dem), dtype=np.int32)
        so_don = int((dem == 1).sum())
        tok = hang[inv]
        del inv, hang, dem
        rv = np.repeat(np.arange(len(vi_tri), dtype=np.int32), so)
        thu_tu = np.lexsort((tok, rv))         # trong moi review: hiem truoc
        tok = tok[thu_tu]
        del thu_tu
        dau = np.concatenate(([0], np.cumsum(so)))
        # do dai tien to; tru 1e-9 de 0,8 * 5 = 4,000...1 khong bi ceil len 5
        tien_to = so - np.ceil(nguong * so - 1e-9).astype(np.int64) + 1
        trong_tt = np.arange(len(tok)) - dau[rv] < tien_to[rv]
        giu = trong_tt & (tok >= so_don)
        t_tt, r_tt = tok[giu], rv[giu]
        del trong_tt, giu, rv
        sap = np.lexsort((so[r_tt], t_tt))     # moi nhom cum: review ngan truoc de cat theo do dai
        t_tt, r_tt = t_tt[sap], r_tt[sap]
        bien = np.flatnonzero(np.diff(t_tt)) + 1
        da_so = set()
        u_r = ma_u[vi_tri]
        cua_review = [None] * len(vi_tri)

        def tap_cum(r):
            if cua_review[r] is None:
                cua_review[r] = set(tok[dau[r]:dau[r + 1]].tolist())
            return cua_review[r]
        co = np.zeros(len(vi_tri), bool)
        for ds in np.split(r_tt, bien):
            if len(ds) < 2:
                continue
            n_ds = so[ds]
            tren = np.searchsorted(n_ds, n_ds / nguong + 1e-9, side="right")   # |t| <= |s| / nguong
            for a in range(len(ds) - 1):
                x = int(ds[a])
                for b in range(a + 1, int(tren[a])):
                    y = int(ds[b])
                    if u_r[x] == u_r[y] or (co[x] and co[y]):
                        continue
                    khoa = (x, y) if x < y else (y, x)
                    if khoa in da_so:
                        continue
                    da_so.add(khoa)
                    s, t = tap_cum(x), tap_cum(y)
                    chung = len(s & t)
                    if chung >= nguong * (len(s) + len(t) - chung):
                        co[x] = co[y] = True
        trung[vi_tri[co]] = True
    return pd.Series(trung, index=uid).groupby(level=0).any()


def cau_ket(user_id, product_id, thoi_gian, cua_so_ngay=3, so_sp=3, toi_da_moi_cua_so=50):
    """Series user_id -> True neu user cung review >= so_sp SP voi mot nguoi khac (cach nhau <= cua_so_ngay)."""
    ts = pd.to_datetime(pd.Series(list(thoi_gian)))
    ms = ((ts - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).to_numpy()
    ma_u, ten_u = pd.factorize(pd.Series(list(user_id)).astype(str))
    d = pd.DataFrame({"u": ma_u, "p": pd.Series(list(product_id)).astype(str).to_numpy(), "t": ms})
    d = d.sort_values(["p", "t"], kind="stable")
    cs = cua_so_ngay * MS_NGAY
    cap_sp = set()
    for p, g in d.groupby("p", sort=False):
        u, t = g["u"].to_numpy(), g["t"].to_numpy()
        cuoi = np.searchsorted(t, t + cs, side="right")
        dau = np.searchsorted(t, t - cs, side="left")
        for i in range(len(g)):
            if cuoi[i] - dau[i] - 1 > toi_da_moi_cua_so:
                continue
            for j in range(i + 1, cuoi[i]):
                if u[i] != u[j]:
                    a, b = (u[i], u[j]) if u[i] < u[j] else (u[j], u[i])
                    cap_sp.add((a, b, p))
    dem = defaultdict(int)
    for a, b, _ in cap_sp:
        dem[(a, b)] += 1
    mx = np.zeros(len(ten_u), dtype=np.int64)
    for (a, b), n in dem.items():
        mx[a] = max(mx[a], n)
        mx[b] = max(mx[b], n)
    return pd.Series(mx >= so_sp, index=ten_u)
