"""Nhanh san pham (ban C, hang so giu nguyen) tren mau Hollenbeck da dich. PLAN_ghep_hoc_hollenbeck.md.
  a) mo hinh doan sao: TF-IDF + LR (C=8, class_weight None theo s2_ket_qua.json) hoc tren TOAN BO comment Tiki
  b) co tung comment (s3), diem lech theo san pham + bootstrap (s4 ban C), khen lap (s10; top 10 % trong mau)
Can ket_qua_goi/ket_qua_tung_review.csv (lay chep_noi_dung, ten_lop). Ra: data/ghep_hoc/sp_comment.parquet, sp_san_pham.csv"""
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, "san_pham_text"))
THU = os.path.join(GOC, "data", "ghep_hoc")
TIKI = os.path.join(GOC, "data", "tiki", "san_pham_text")

# --- a) doan sao
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("s2", os.path.join(GOC, "san_pham_text", "s2_doan_sao.py"))
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402


def vec():  # giong s2_doan_sao.vec
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_features=300_000,
                           sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")


tk = pd.read_parquet(os.path.join(TIKI, "comment.parquet"), columns=["comment", "rating"])
v = vec()
m = LogisticRegression(C=8.0, max_iter=2000).fit(v.fit_transform(tk.comment), tk.rating.to_numpy())

g = pd.read_csv(os.path.join(THU, "ket_qua_goi", "ket_qua_tung_review.csv"), low_memory=False,
                usecols=["review_id", "user_id", "product_id", "rating", "thoi_gian", "comment", "la_mau",
                         "ten_lop", "chep_noi_dung"])
t = g[(g.la_mau.astype(str) == "True") & g.comment.fillna("").str.strip().ne("")].copy()
t["comment"] = t.comment.astype(str)
t["sao_nd"] = m.predict_proba(v.transform(t.comment)) @ m.classes_.astype(float)

# --- b) co (s3, giu nguyen hang so va tu dien)
src = open(os.path.join(GOC, "san_pham_text", "s3_co.py"), encoding="utf-8").read()
TU_CHUNG = set(src.split('TU_CHUNG = set("""')[1].split('"""')[0].split())
TU = re.compile(r"\w+", re.UNICODE)
tok = t.comment.str.lower().map(TU.findall)
t["chung_chung"] = (tok.map(len) <= 8) | tok.map(lambda w: all(x in TU_CHUNG for x in w))
t["cu_the"] = ~t.chung_chung
t["co_lech_sao"] = (t.rating - t.sao_nd).abs() >= 2.0
t["co_che_lech"] = (t.rating <= 2) & ((t.ten_lop == "spam_2_chi_noi_shop") | (t.sao_nd >= 4))
t["co_chep"] = t.chep_noi_dung.astype(str).eq("True")
ct = t[t.cu_the].groupby("product_id").sao_nd.agg(sao_nd_cu_the="mean", n_cu_the="size")
t = t.merge(ct, on="product_id", how="left")
t["co_khen_lo"] = (t.rating == 5) & t.chung_chung & (t.n_cu_the >= 5) & (t.sao_nd_cu_the < 4.0)
t["bi_co"] = t[["co_lech_sao", "co_khen_lo", "co_che_lech", "co_chep"]].any(axis=1)   # ban C: khong tinh spam
t["tin_cay"] = t.cu_the & ~t.bi_co


def chuan(x):  # s10_khen_lap.chuan
    s = unicodedata.normalize("NFC", str(x)).lower().strip()
    k = " ".join(re.sub(r"[^\w\s]", " ", s).split())
    return k if k else s


t["kt"] = t.comment.map(chuan)
k5 = t[t.rating == 5]
t["co_khen_lap"] = k5.groupby(["product_id", "kt"]).review_id.transform("size").reindex(t.index).fillna(0) > 1

rng = np.random.default_rng(42)


def chenh(r, tc):
    return r.mean() - (r[tc].sum() + 10 * r.mean()) / (tc.sum() + 10)


dong = []
for pid, x in t.groupby("product_id"):
    r, tc = x.rating.to_numpy(float), x.tin_cay.to_numpy()
    du = len(x) >= 20
    c0 = chenh(r, tc)
    bs = np.array([chenh(r[i], tc[i]) for i in rng.integers(0, len(x), size=(200, len(x)))]) if du else np.array([np.nan])
    dong.append({"product_id": pid, "so_comment": len(x), "du_20": du, "chenh": c0 if du else np.nan,
                 "ci_thap": np.percentile(bs, 2.5) if du else np.nan, "ti_le_co": x.bi_co.mean(),
                 "ti_le_chung_chung": x.chung_chung.mean(), "ti_le_khen_lap": x.co_khen_lap.mean()})
p = pd.DataFrame(dong)
p["muc_nghi"] = np.select([(p.chenh >= 0.5) & (p.ci_thap > 0), (p.chenh >= 0.3) & (p.ci_thap > 0)], [2, 1], 0)
p["muc_khen_lap"] = (p.ti_le_khen_lap >= p.ti_le_khen_lap.quantile(.9)) & (p.ti_le_khen_lap > 0)
t.drop(columns=["kt"]).to_parquet(os.path.join(THU, "sp_comment.parquet"), index=False)
p.to_csv(os.path.join(THU, "sp_san_pham.csv"), index=False)
print(f"comment {len(t):,} | SP {len(p)} (>=20: {p.du_20.sum()}) | muc_nghi {p.muc_nghi.value_counts().to_dict()}")
print("co:", {c: round(t[c].mean(), 3) for c in ["chung_chung", "co_lech_sao", "co_khen_lo", "co_che_lech", "co_chep", "co_khen_lap"]})
