# -*- coding: utf-8 -*-
"""v13 (bao_cao/KIEM_CHUNG_V13.md muc 6, 7.4): mang san pham cua He va cs. (PNAS 2022). Canh = 2 SP co nguoi viet chung;
degree = tong so nguoi chung voi cac SP khac. Khu do pho bien: xep hang degree TRONG tung nhom phan vi so review cua SP,
co = top 10 % trong nhom. Goi chi dung de ghi ly do (khong doi muc)."""
import numpy as np
import pandas as pd
from scipy import sparse

SO_SP_TOI_THIEU = 20      # it SP hon -> khong chia duoc nhom, khong co


def degree_san_pham(sp, nguoi):
    d = pd.DataFrame({"s": pd.Series(list(sp)).astype(str), "u": pd.Series(list(nguoi)).astype(str)}).drop_duplicates()
    ma_s, ten_s = pd.factorize(d.s, sort=True)
    ma_u, ten_u = pd.factorize(d.u)
    A = sparse.csr_matrix((np.ones(len(d), np.int64), (ma_s, ma_u)), shape=(len(ten_s), len(ten_u)))
    P = (A @ A.T).tocsr()
    deg = np.asarray(P.sum(axis=1)).ravel() - np.asarray(P.diagonal()).ravel()
    return pd.Series(deg, index=pd.Index(ten_s, name="sp"))


def co_mang_tuong_doi(sp, nguoi, so_nhom=10):
    """Series SP -> True neu degree thuoc top 10 % trong nhom SP co so review tuong tu."""
    s = pd.Series(list(sp)).astype(str)
    deg = degree_san_pham(s, nguoi)
    if len(deg) < SO_SP_TOI_THIEU:
        return pd.Series(False, index=deg.index)
    n = s.value_counts().reindex(deg.index).to_numpy()
    k = int(max(1, min(so_nhom, len(deg) // SO_SP_TOI_THIEU)))
    nhom = pd.qcut(pd.Series(n).rank(method="first"), k, labels=False).to_numpy()
    hang = pd.Series(deg.to_numpy()).groupby(nhom).rank(pct=True, method="average").to_numpy()
    return pd.Series((hang > 0.90) & (deg.to_numpy() > 0), index=deg.index)
