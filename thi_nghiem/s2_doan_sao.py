# -*- coding: utf-8 -*-
"""B2: mo hinh noi dung -> so sao (TF-IDF + LR 5 lop, sao = ky vong).
Chon C / class_weight tren val, bao cao tren test (train chi tren train).
Roi du doan cheo 5 phan theo san pham (GroupKFold) cho MOI comment -> sao_nd."""
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, mean_absolute_error
from sklearn.model_selection import GroupKFold

THU = Path(r"D:\hanh_vi_v2\data\tiki\san_pham_text")
t = pd.read_parquet(THU / "comment.parquet")
y = t.rating.to_numpy()
SAO = np.arange(1, 6)


def vec():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_features=300_000,
                           sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")


def ky_vong(m, X):
    return m.predict_proba(X) @ m.classes_.astype(float)


def do(yt, e):
    am, duong = yt <= 2, yt >= 4
    m = am | duong
    return {"MAE": round(mean_absolute_error(yt, e), 4),
            "AUC_che_khen": round(roc_auc_score(duong[m], e[m]), 4)}


tr, va, te = (t.phan == "train").to_numpy(), (t.phan == "val").to_numpy(), (t.phan == "test").to_numpy()
v = vec()
Xtr = v.fit_transform(t.comment[tr])
Xva, Xte = v.transform(t.comment[va]), v.transform(t.comment[te])

kq = {"nen": {"luon_5_sao_MAE_test": round(float(np.mean(np.abs(y[te] - 5))), 4),
              "trung_binh_train_MAE_test": round(float(np.mean(np.abs(y[te] - y[tr].mean()))), 4)},
      "chon_tren_val": []}
tot = None
for cw in [None, "balanced"]:
    for C in [0.5, 2.0, 8.0]:
        t0 = time.time()
        m = LogisticRegression(C=C, class_weight=cw, max_iter=2000)
        m.fit(Xtr, y[tr])
        r = {"class_weight": str(cw), "C": C, **do(y[va], ky_vong(m, Xva)), "giay": round(time.time() - t0)}
        kq["chon_tren_val"].append(r)
        print(r, flush=True)
        if tot is None or r["MAE"] < tot[0]["MAE"]:
            tot = (r, m)
r, m = tot
kq["chon"] = {"class_weight": r["class_weight"], "C": r["C"]}
kq["test"] = do(y[te], ky_vong(m, Xte))
kq["dat"] = bool(kq["test"]["MAE"] < kq["nen"]["luon_5_sao_MAE_test"] and kq["test"]["AUC_che_khen"] >= 0.85)
print("TEST", kq["test"], "| luon 5 sao MAE", kq["nen"]["luon_5_sao_MAE_test"], "| DAT", kq["dat"], flush=True)

# du doan cheo cho moi comment (moi comment duoc cham boi mo hinh khong hoc no)
sao_nd = np.zeros(len(t))
cw = None if r["class_weight"] == "None" else r["class_weight"]
for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(t, y, groups=t.product_id)):
    v = vec()
    Xa = v.fit_transform(t.comment.iloc[a])
    mm = LogisticRegression(C=r["C"], class_weight=cw, max_iter=2000).fit(Xa, y[a])
    sao_nd[b] = ky_vong(mm, v.transform(t.comment.iloc[b]))
    print("fold", k, flush=True)
kq["cheo_5_phan_tat_ca"] = do(y, sao_nd)
pd.DataFrame({"review_id": t.review_id, "sao_nd": sao_nd}).to_parquet(THU / "sao_nd.parquet", index=False)
(THU / "s2_ket_qua.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(kq["cheo_5_phan_tat_ca"]))
