# -*- coding: utf-8 -*-
"""v13c (bao_cao/KIEM_CHUNG_V13.md muc 11b; nguoi dung chon 06/11/2026): review SOM va CUC DOAN + LECH (Mukherjee KDD 2013).
- ETF: review trong 213 ngay (7 thang) ke tu review dau tien cua SP trong file;
- EXT: 1 hoac 5 sao;
- DEV: |sao - trung binh sao cac review KHAC cua SP trong file| / 4 > 0,63 (beta2). SP khong co review khac -> khong co.
YelpZip, nguoi 1 review, review goi chua gui di: lift 2,41 / 2,00, bi loc 47 / 39 %; Amazon 2018 L4 1,28. Chua dat quy tac
(nua B 1,997 < 2) -> goi chi dung cho muc 'kiem_tra_sau'."""
import numpy as np
import pandas as pd

BETA2 = 0.63
ETF_NGAY = 213


def som_cuc_doan_lech(product_id, thoi_gian, rating):
    """Mang bool cap review: ETF & EXT & DEV."""
    d = pd.DataFrame({"sp": pd.Series(list(product_id)).astype(str),
                      "ngay": pd.to_datetime(pd.Series(list(thoi_gian))),
                      "sao": pd.to_numeric(pd.Series(list(rating)), errors="coerce")})
    g = d.groupby("sp")
    n = g.sao.transform("count").to_numpy()
    tong = g.sao.transform("sum").to_numpy()
    sao = d.sao.to_numpy(float)
    tb_khac = np.divide(tong - sao, n - 1, out=np.full(len(d), np.nan), where=n > 1)
    dev = np.abs(sao - tb_khac) / 4 > BETA2
    ext = np.isin(sao, (1.0, 5.0))
    etf = (d.ngay - g.ngay.transform("min")).dt.days.to_numpy() <= ETF_NGAY
    return etf & ext & dev
