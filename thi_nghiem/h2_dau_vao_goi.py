"""Tao dau vao cho goi_ket_hop: mau Hollenbeck da dich (co chu) + lich su Amazon 2023 cua nguoi viet (khong chu).
PLAN: bao_cao/PLAN_ghep_hoc_hollenbeck.md. Ra: data/ghep_hoc/dau_vao_goi.csv"""
import os
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RA = os.path.join(GOC, "data", "ghep_hoc")
os.makedirs(RA, exist_ok=True)

d = pd.read_csv(os.path.join(GOC, "data", "can_dich", "hollenbeck_da_dich.csv"), dtype=str, keep_default_na=False,
                encoding="utf-8-sig")
vi = d.review_text_vi.str.strip()
hong = (vi == "") | vi.str.startswith("Rat thich san pham nay")
d["comment"] = vi.where(~hong, "")
n = pd.read_csv(os.path.join(GOC, "data", "can_dich", "hollenbeck_mau_A_day_du.csv"), low_memory=False,
                usecols=["review_id", "reviewer_id", "review_date"])
d = d.merge(n, on="review_id", validate="1:1")
g = pd.read_parquet(os.path.join(GOC, "data", "v6", "hollenbeck_ghep.parquet"),
                    columns=["review_id", "verified_purchase"])
d = d.merge(g, on="review_id", how="left")
mau = pd.DataFrame({"review_id": d.review_id, "user_id": d.reviewer_id, "product_id": d.asin,
                    "rating": d.review_rating.astype(float),
                    "thoi_gian": pd.to_datetime(d.review_date).dt.strftime("%Y-%m-%d 12:00"),
                    "da_mua": d.verified_purchase.fillna(True).astype(bool), "comment": d.comment, "la_mau": True})

l = pd.read_parquet(os.path.join(GOC, "data", "v6", "lich_su_amazon2023.parquet"),
                    columns=["user_id", "parent_asin", "rating", "timestamp", "verified_purchase"])
l = l[l.user_id.isin(set(mau.user_id))].copy()
l["ngay"] = pd.to_datetime(l.timestamp, unit="ms").dt.strftime("%Y-%m-%d")
khoa = set(zip(mau.user_id, mau.thoi_gian.str[:10], mau.rating))
trung = [(u, a, r) in khoa for u, a, r in zip(l.user_id, l.ngay, l.rating.astype(float))]
l = l[~pd.Series(trung, index=l.index)]
ls = pd.DataFrame({"review_id": "ls_" + pd.Series(range(len(l))).astype(str).values, "user_id": l.user_id.values,
                   "product_id": l.parent_asin.values, "rating": l.rating.astype(float).values,
                   "thoi_gian": pd.to_datetime(l.timestamp, unit="ms").dt.strftime("%Y-%m-%d %H:%M").values,
                   "da_mua": l.verified_purchase.astype(bool).values, "comment": "", "la_mau": False})
ra = pd.concat([mau, ls], ignore_index=True)
ra.to_csv(os.path.join(RA, "dau_vao_goi.csv"), index=False, encoding="utf-8")
print(f"mau {len(mau):,} (co chu {(mau.comment != '').sum():,}, hong {int(hong.sum())}) | lich su {len(ls):,} "
      f"(bo trung {sum(trung):,}) | tong {len(ra):,}")
