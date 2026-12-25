# -*- coding: utf-8 -*-
"""Doc ket_qua_tung_review.csv da duoc nguoi kiem duyet dien cot kiem_duyet_ket_luan (dung / sai), tinh ti le 'dung'
cua tung vung don dap va tung muc (khoang Wilson 95 %), roi de xuat co nen doi vai tro vung 10 (v9, PLAN_v9_hai_vung.md).

    ..\\text\\.venv\\Scripts\\python danh_gia_kiem_duyet.py ket_qua\\ket_qua_tung_review.csv

'dung' = nguoi kiem duyet xac nhan review / tai khoan dang ngo that su; 'sai' = review that bi gan co nham."""
import math
import sys

import pandas as pd

TOI_THIEU = 50          # it hon thi chua du nhan de ket luan
BO_VUNG_10 = 0.10       # can tren ti le dung cua vung 10 < 10 % -> de xuat bo vung 10


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    giua = (p + z * z / (2 * n)) / (1 + z * z / n)
    rong = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, giua - rong), min(1.0, giua + rong)


def bang(df, cot):
    ra = []
    for g, x in df.groupby(cot):
        k, n = int((x["kl"] == "dung").sum()), len(x)
        duoi, tren = wilson(k, n)
        ra.append({cot: g, "so_da_kiem": n, "so_dung": k, "ti_le_dung": round(k / n, 3),
                   "duoi_95": round(duoi, 3), "tren_95": round(tren, 3)})
    return pd.DataFrame(ra)


def de_xuat(theo_vung):
    v = theo_vung.set_index("vung_dong_dap")
    if not {"top_5", "top_5_10"} <= set(v.index) or (v.loc[["top_5", "top_5_10"], "so_da_kiem"] < TOI_THIEU).any():
        return f"chua du nhan: can >= {TOI_THIEU} review da kiem o moi vung (top_5, top_5_10)"
    if v.loc["top_5_10", "tren_95"] < BO_VUNG_10:
        return "bo vung 10: dat VUNG_10_GIONG_VUNG_5 = False hoac nang NGUONG_XEP_HANG len 0,95 (ma_nguon/ket_hop_3_tang.py)"
    if v.loc["top_5_10", "duoi_95"] >= v.loc["top_5", "duoi_95"]:
        return "gop vung 10 vao vung 5: giu VUNG_10_GIONG_VUNG_5 = True"
    return "giu nguyen"


def main(duong_dan):
    df = pd.read_csv(duong_dan)
    df["kl"] = df["kiem_duyet_ket_luan"].fillna("").astype(str).str.strip().str.lower()
    da = df[df["kl"].isin(["dung", "sai"])].copy()
    print(f"Da kiem {len(da)} / {len(df)} review")
    if da.empty:
        print("Chua co review nao duoc dien 'dung' / 'sai' o cot kiem_duyet_ket_luan")
        return None
    da["vung_dong_dap"] = da["vung_dong_dap"].fillna("").replace("", "ngoai_vung")
    theo_vung, theo_muc = bang(da, "vung_dong_dap"), bang(da, "muc")
    print(theo_vung.to_string(index=False))
    print(theo_muc.to_string(index=False))
    dx = de_xuat(theo_vung)
    print("De xuat:", dx)
    return theo_vung, theo_muc, dx


if __name__ == "__main__":
    main(sys.argv[1])
