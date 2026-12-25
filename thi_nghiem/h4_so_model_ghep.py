"""So cac model ghep 3 nhanh tren Hollenbeck da dich. Quy tac: bao_cao/PLAN_ghep_hoc_hollenbeck.md (viet truoc).
Ra: data/ghep_hoc/h4_ket_qua.json, h4_ket_qua.md"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THU = os.path.join(GOC, "data", "ghep_hoc")
HAT, LAN = 42, 1000
THU_TU = {"binh_thuong": 0, "kiem_tra_sau": 0.5, "theo_doi": 1, "chua_du_du_lieu": 1, "kiem_tra_lai": 1.5,
          "review_xau": 2, "nghi_viet_kheo": 3, "can_xem": 3, "rat_nghi": 4}

# ---------- du lieu
g = pd.read_csv(os.path.join(THU, "ket_qua_goi", "ket_qua_tung_review.csv"), low_memory=False)
g = g[g.la_mau.astype(str) == "True"].copy()
c = pd.read_parquet(os.path.join(THU, "sp_comment.parquet"),
                    columns=["review_id", "sao_nd", "chung_chung", "co_lech_sao", "co_khen_lo", "co_che_lech",
                             "co_khen_lap"])
p = pd.read_csv(os.path.join(THU, "sp_san_pham.csv"))
n = pd.read_csv(os.path.join(GOC, "data", "can_dich", "hollenbeck_mau_A_day_du.csv"), low_memory=False,
                usecols=["review_id", "fake_review_product", "reviewer_labeled_fake", "reviewer_labeled_honest"])
d = g.merge(c, on="review_id", how="left").merge(p, on="product_id", how="left").merge(n, on="review_id", validate="1:1")
b = lambda s: s.astype(str).str.lower().eq("true").astype(float)
X = pd.DataFrame(index=d.index)
COT = {"sao": ["rating"],
       "comment": ["p_lop_0", "p_lop_1", "p_lop_2", "p_lop_3", "sao_nd", "lech_sao_tuyet_doi", "chung_chung",
                   "co_lech_sao", "co_khen_lo", "co_che_lech", "co_khen_lap"],
       "hoat_dong": ["xh_T_burst", "xh_T_promoter", "xh_T_demoter", "xh_T_unverified", "xh_T_variant_spam", "chua_du",
                     "cung_1_ngay", "khoang_ngan", "cau_ket", "chep_noi_dung", "log_so_review", "sp_bung_no_tk_moi"],
       "san_pham": ["chenh", "ci_thap", "ti_le_co", "ti_le_chung_chung", "ti_le_khen_lap", "log_so_comment", "muc_nghi"]}
X["rating"] = d.rating.astype(float)
co_chu = d.ten_lop.ne("khong_co_text")
for k in range(4):
    X[f"p_lop_{k}"] = d[f"p_lop_{k}"].where(co_chu)
X["sao_nd"] = d.sao_nd
X["lech_sao_tuyet_doi"] = (d.rating - d.sao_nd).abs()
for k in ["chung_chung", "co_lech_sao", "co_khen_lo", "co_che_lech", "co_khen_lap"]:
    X[k] = b(d[k]).where(d.sao_nd.notna())
for k in ["xh_T_burst", "xh_T_promoter", "xh_T_demoter", "xh_T_unverified", "xh_T_variant_spam"]:
    X[k] = pd.to_numeric(d[k], errors="coerce")
X["chua_du"] = X.xh_T_burst.isna().astype(float)
for k in ["cung_1_ngay", "khoang_ngan", "cau_ket", "chep_noi_dung", "sp_bung_no_tk_moi"]:
    X[k] = b(d[k])
X["log_so_review"] = np.log1p(d.so_review_file.astype(float))
for k in ["chenh", "ci_thap", "ti_le_co", "ti_le_chung_chung", "ti_le_khen_lap", "muc_nghi"]:
    X[k] = d[k].astype(float)
X["log_so_comment"] = np.log1p(d.so_comment.astype(float))
TAT_CA = sum(COT.values(), [])

# chia theo san pham, phan tang theo nhan SP (giong muc 'chia' cua ke hoach)
sp = d.groupby("product_id").fake_review_product.first()
rng = np.random.default_rng(HAT)
phan = {}
for nhan in (True, False):
    a = np.array(sorted(sp[sp == nhan].index))
    rng.shuffle(a)
    k1, k2 = int(.6 * len(a)), int(.8 * len(a))
    phan.update({x: "train" for x in a[:k1]} | {x: "val" for x in a[k1:k2]} | {x: "test" for x in a[k2:]})
d["phan"] = d.product_id.map(phan)
gia, that = d.reviewer_labeled_fake.eq(1), d.reviewer_labeled_honest.eq(1)
y = pd.Series(np.where(gia & ~that, 1, np.where(that & ~gia, 0, -1)), index=d.index)
L = y >= 0
tr, va, te = (L & d.phan.eq(s) for s in ("train", "val", "test"))
yt, sp_te = y[te].to_numpy(), d.product_id[te].to_numpy()


def ong(m):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(), m)


def model(ten, ts, ytr):
    w = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    if ten == "LR":
        return ong(LogisticRegression(C=ts, max_iter=2000, class_weight="balanced"))
    if ten == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(max_depth=ts[0], n_estimators=ts[1], learning_rate=0.05, tree_method="hist", n_jobs=8,
                             random_state=HAT, scale_pos_weight=w)
    if ten == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(num_leaves=ts[0], n_estimators=ts[1], learning_rate=0.05, random_state=HAT,
                              scale_pos_weight=w, verbose=-1)
    if ten == "RandomForest":
        return ong(RandomForestClassifier(n_estimators=400, min_samples_leaf=ts, class_weight="balanced", n_jobs=8,
                                          random_state=HAT))
    if ten == "ExtraTrees":
        return ong(ExtraTreesClassifier(n_estimators=400, min_samples_leaf=ts, class_weight="balanced", n_jobs=8,
                                        random_state=HAT))
    if ten == "HistGB":
        return HistGradientBoostingClassifier(max_depth=ts[0], max_iter=ts[1], learning_rate=0.05,
                                              class_weight="balanced", random_state=HAT)
    if ten == "MLP":
        return ong(MLPClassifier(hidden_layer_sizes=ts, alpha=1e-3, max_iter=500, early_stopping=True, random_state=HAT))
    if ten == "SVM":
        return ong(SVC(C=ts, kernel="rbf", probability=True, class_weight="balanced", random_state=HAT))
    if ten == "KNN":
        return ong(KNeighborsClassifier(n_neighbors=ts, weights="distance"))
    if ten == "NaiveBayes":
        return ong(GaussianNB())


LUOI = {"LR": [0.01, 0.1, 1, 10], "XGBoost": [(d_, n_) for d_ in (2, 3, 4) for n_ in (200, 500)],
        "LightGBM": [(l_, n_) for l_ in (7, 15, 31) for n_ in (200, 500)], "RandomForest": [1, 5, 20],
        "ExtraTrees": [1, 5, 20], "HistGB": [(d_, n_) for d_ in (3, None) for n_ in (200, 500)],
        "MLP": [(32,), (64, 32), (128, 64)], "SVM": [0.3, 1, 3], "KNN": [15, 51, 151], "NaiveBayes": [None]}


def hoc(ten, cot):
    """Chon tham so tren val (PR-AUC). Tra (diem tren moi dong, tham so, PR-AUC val)."""
    best = None
    for ts in LUOI[ten]:
        m = model(ten, ts, y[tr].to_numpy()).fit(X.loc[tr, cot], y[tr])
        ap = average_precision_score(y[va], m.predict_proba(X.loc[va, cot])[:, 1])
        if best is None or ap > best[2]:
            best = (m, ts, ap)
    return best[0].predict_proba(X[cot])[:, 1], best[1], best[2]


# bootstrap cap theo san pham tren test
u, ma = np.unique(sp_te, return_inverse=True)
W = np.stack([np.bincount(np.random.default_rng(HAT + i).integers(0, len(u), len(u)), minlength=len(u))[ma]
              for i in range(LAN)])


def ci(s):
    v = [average_precision_score(yt, s, sample_weight=w) for w in W if (w * yt).sum() > 0]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def ci_hieu(s1, s2):
    v = [average_precision_score(yt, s1, sample_weight=w) - average_precision_score(yt, s2, sample_weight=w)
         for w in W if (w * yt).sum() > 0]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def chi_so(s, sval):
    pr, rc, t = precision_recall_curve(y[va], sval)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    ng = t[np.argmax(f1)]
    co = s >= ng
    tp = (co & (yt == 1)).sum()
    return {"pr_auc_test": float(average_precision_score(yt, s)), "pr_auc_ci95": ci(s),
            "roc_auc_test": float(roc_auc_score(yt, s)), "precision": float(tp / max(co.sum(), 1)),
            "recall": float(tp / (yt == 1).sum())}


kq = {"so_review_nhan": {k: int(v.sum()) for k, v in (("train", tr), ("val", va), ("test", te))},
      "ti_le_gia_test": float(yt.mean()), "moc": {}, "model": {}, "bo_nhanh": {}}
diem = {}
# moc
moc = {"chi_so_sao": X.rating, "bang_tay": d.muc.map(THU_TU).astype(float),
       "chenh_san_pham": X.chenh.fillna(X.chenh.median())}
for k, s in moc.items():
    diem[k] = s.to_numpy()
    kq["moc"][k] = chi_so(s[te].to_numpy(), s[va].to_numpy()) | {"pr_auc_val": float(average_precision_score(y[va], s[va]))}
    print(k, round(kq["moc"][k]["pr_auc_test"], 3), flush=True)
for ten in LUOI:
    s, ts, ap = hoc(ten, TAT_CA)
    diem[ten] = s
    kq["model"][ten] = {"tham_so": str(ts), "pr_auc_val": float(ap)} | chi_so(s[te.to_numpy()], s[va.to_numpy()])
    print(ten, ts, "val", round(ap, 3), "test", round(kq["model"][ten]["pr_auc_test"], 3), flush=True)
tot = max(kq["model"], key=lambda k: kq["model"][k]["pr_auc_val"])
kq["model_tot_nhat_theo_val"] = tot
st = diem[tot][te.to_numpy()]
for k in moc:
    kq["moc"][k]["hieu_voi_model_tot_ci95"] = ci_hieu(st, diem[k][te.to_numpy()])
for nh in ("comment", "hoat_dong", "san_pham"):
    s, ts, ap = hoc(tot, [c_ for c_ in TAT_CA if c_ not in COT[nh]])
    diem[f"bo_{nh}"] = s
    kq["bo_nhanh"][nh] = {"pr_auc_val": float(ap), "pr_auc_test": float(average_precision_score(yt, s[te.to_numpy()])),
                          "hieu_du_tru_bo_ci95": ci_hieu(st, s[te.to_numpy()])}
    print("bo", nh, round(kq["bo_nhanh"][nh]["pr_auc_test"], 3), kq["bo_nhanh"][nh]["hieu_du_tru_bo_ci95"], flush=True)

# nhan phu: theo san pham (diem SP = trung binh diem moi review cua SP), SP test
d["_s"] = diem[tot]
q = d[d.phan.eq("test")].groupby("product_id").agg(s=("_s", "mean"), y=("fake_review_product", "first"),
                                                    chenh=("chenh", "first"))
kq["nhan_san_pham"] = {"so_sp_test": int(len(q)), "auc_model_tot": float(roc_auc_score(q.y, q.s)),
                       "auc_chenh_sp_du_20": float(roc_auc_score(q.y[q.chenh.notna()], q.chenh.dropna()))}
json.dump(kq, open(os.path.join(THU, "h4_ket_qua.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame({"review_id": d.review_id, "product_id": d.product_id, "phan": d.phan, "y": y,
              "sp_gia": d.fake_review_product, **diem}).to_parquet(os.path.join(THU, "h4_diem.parquet"), index=False)

r = [f"# So model ghép 3 nhánh trên Hollenbeck đã dịch\n\nQuy tắc: `bao_cao/PLAN_ghep_hoc_hollenbeck.md`. "
     f"Review có nhãn tay: train {kq['so_review_nhan']['train']:,}, val {kq['so_review_nhan']['val']:,}, "
     f"test {kq['so_review_nhan']['test']:,}; tỉ lệ giả trên test {kq['ti_le_gia_test']:.1%}.\n",
     "| Model | PR-AUC val | PR-AUC test (CI 95%) | ROC-AUC test | Precision | Recall |", "|---|---|---|---|---|---|"]
for k, v in sorted({**kq["moc"], **kq["model"]}.items(), key=lambda x: -x[1]["pr_auc_val"]):
    r.append(f"| {k}{' **(tốt nhất theo val)**' if k == tot else ''} | {v['pr_auc_val']:.3f} | {v['pr_auc_test']:.3f} "
             f"[{v['pr_auc_ci95'][0]:.3f}; {v['pr_auc_ci95'][1]:.3f}] | {v['roc_auc_test']:.3f} | {v['precision']:.2f} | {v['recall']:.2f} |")
r += ["", f"## {tot} hơn mốc (hiệu PR-AUC test, CI 95%)", ""]
r += [f"- {k}: [{v['hieu_voi_model_tot_ci95'][0]:+.3f}; {v['hieu_voi_model_tot_ci95'][1]:+.3f}]" for k, v in kq["moc"].items()]
r += ["", f"## Bỏ từng nhánh ({tot})", ""]
r += [f"- bỏ {k}: PR-AUC test {v['pr_auc_test']:.3f}, đủ − bỏ [{v['hieu_du_tru_bo_ci95'][0]:+.3f}; {v['hieu_du_tru_bo_ci95'][1]:+.3f}]"
      for k, v in kq["bo_nhanh"].items()]
r += ["", f"## Nhãn sản phẩm (phụ): {kq['nhan_san_pham']['so_sp_test']} SP test",
      f"AUC {tot} {kq['nhan_san_pham']['auc_model_tot']:.3f} | AUC chenh (SP ≥ 20 comment) {kq['nhan_san_pham']['auc_chenh_sp_du_20']:.3f}"]
open(os.path.join(THU, "h4_ket_qua.md"), "w", encoding="utf-8").write("\n".join(r) + "\n")
print("\n".join(r))
