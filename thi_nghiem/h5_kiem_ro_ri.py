"""Kiem tra sau h4 (khong co trong ke hoach, them vi ket qua cao bat thuong): nhan tay gan nhu trung nhan san pham
(SP mua gia: 96 % review co nhan la gia; SP khong: 98 % la that). Do model phan biet review TRONG CUNG SP (test)."""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_parquet(r"D:\hanh_vi_v2\data\ghep_hoc\h4_diem.parquet")
t = d[(d.phan == "test") & (d.y >= 0)]
cot = [c for c in d.columns if c not in ("review_id", "product_id", "phan", "y", "sp_gia")]
print("test co nhan", len(t), "| SP mua gia: gia", int(((t.sp_gia) & (t.y == 1)).sum()), "that", int(((t.sp_gia) & (t.y == 0)).sum()),
      "| SP khong: gia", int(((~t.sp_gia) & (t.y == 1)).sum()), "that", int(((~t.sp_gia) & (t.y == 0)).sum()))
for c in cot:
    s = t[c] - t.groupby("product_id")[c].transform("mean")      # bo phan chung cua SP -> chi so trong SP
    m = t.groupby("product_id").y.transform("nunique") > 1       # SP co ca gia va that
    a_trong = roc_auc_score(t.y[m], s[m]) if m.sum() else np.nan
    a_nhan_sp = roc_auc_score(t.y, t.sp_gia.astype(float))
    print(f"{c:16s} AUC tong {roc_auc_score(t.y, t[c]):.3f} | AUC trong cung SP {a_trong:.3f} (n={int(m.sum())})")
print(f"chi dung nhan SP (biet SP co mua gia khong): AUC {roc_auc_score(t.y, t.sp_gia.astype(float)):.3f}")
