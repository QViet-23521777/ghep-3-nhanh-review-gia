"""Quyet dinh hoc duoc: LR va XGBoost thay bang quyet dinh dat tay (bao_cao/PLAN_quyet_dinh_hoc.md).

Hoc tren file ket_qua_tung_review.csv cua goi + cot nhan (1 = gia, 0 = that). Cach chia, luoi sieu tham so,
chon nguong lay theo v14 (bao_cao/PLAN_v14_fusion.md): chia theo nguoi 60/20/20 hat 42, chon tren val theo PR-AUC,
nguong lam F1 lon nhat tren val, test cham mot lan + bootstrap theo nguoi 1.000 lan."""
import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COT_VAO = ["p_spam_quyet_dinh", "xh_T_burst", "xh_T_demoter", "chua_du", "cung_1_ngay", "khoang_ngan",
           "chep_noi_dung", "cau_ket", "sp_bung_no_tk_moi", "log_so_review"]
_COT_CO = ["cung_1_ngay", "khoang_ngan", "chep_noi_dung", "cau_ket", "sp_bung_no_tk_moi"]
LUOI = {"lr": [{"C": c} for c in (0.01, 0.1, 1, 10)],
        "xgb": [{"max_depth": d, "n_estimators": n} for d in (2, 3, 4) for n in (100, 300)]}
HAT = 42


def ma_tran(df):
    """Cot dau vao co dinh, cung mot ham cho hoc va cham. Cot co thieu -> 0; diem thieu -> NaN."""
    X = pd.DataFrame(index=df.index)
    for c in ("p_spam_quyet_dinh", "xh_T_burst", "xh_T_demoter"):
        X[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    xh = df["T_burst_xep_hang"] if "T_burst_xep_hang" in df else pd.Series(np.nan, index=df.index)
    X["chua_du"] = pd.to_numeric(xh, errors="coerce").isna().astype(float)
    for c in _COT_CO:
        X[c] = df[c].map(lambda v: 1.0 if v is True or v == 1 or str(v).lower() == "true" else 0.0) if c in df else 0.0
    X["log_so_review"] = np.log1p(pd.to_numeric(df["so_review_file"], errors="coerce")) if "so_review_file" in df else np.nan
    return X[COT_VAO].astype(float)


def chia_theo_nguoi(user_id, hat=HAT):
    """'train' | 'val' | 'test' theo nguoi, 60/20/20 so nguoi (giong code/v14_co_so.chia_ba)."""
    u = np.unique(np.asarray(user_id).astype(str))
    hv = np.random.default_rng(hat).permutation(len(u))
    n1, n2 = int(round(0.6 * len(u))), int(round(0.8 * len(u)))
    nhan = np.empty(len(u), dtype=object)
    nhan[hv[:n1]], nhan[hv[n1:n2]], nhan[hv[n2:]] = "train", "val", "test"
    return pd.Series(nhan, index=u).loc[np.asarray(user_id).astype(str)].to_numpy()


def _model(loai, ts, y_tr):
    if loai == "lr":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                             StandardScaler(), LogisticRegression(C=ts["C"], max_iter=1000, class_weight="balanced"))
    from xgboost import XGBClassifier
    return XGBClassifier(max_depth=ts["max_depth"], n_estimators=ts["n_estimators"], tree_method="hist", n_jobs=8,
                         random_state=HAT, scale_pos_weight=float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1)))


def chon_nguong(y, p):
    """Nguong lam F1 lon nhat (chi goi voi du lieu val)."""
    pr, rc, t = precision_recall_curve(y, p)
    f1 = np.where(pr[:-1] + rc[:-1] > 0, 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12), 0)
    return float(t[np.argmax(f1)])


def chi_so(y, p, nguong):
    co = p >= nguong
    tp = int((co & (y == 1)).sum())
    pr = tp / co.sum() if co.sum() else 0.0
    rc = tp / (y == 1).sum() if (y == 1).sum() else 0.0
    return {"pr_auc": float(average_precision_score(y, p)), "precision": float(pr), "recall": float(rc),
            "f1": float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0, "ti_le_gan_co": float(co.mean()),
            "so_review": int(len(y)), "so_gia": int((y == 1).sum())}


def _ci_pr_auc(y, p, uid, lan=1000, hat=HAT):
    """Khoang 95 % PR-AUC, bootstrap theo nguoi (trong so = so lan nguoi duoc boc)."""
    u, ma = np.unique(uid, return_inverse=True)
    rng = np.random.default_rng(hat)
    kq = []
    for _ in range(lan):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[ma]
        if (w * (y == 1)).sum() == 0:
            continue
        kq.append(average_precision_score(y, p, sample_weight=w))
    return [float(np.quantile(kq, 0.025)), float(np.quantile(kq, 0.975))] if kq else [float("nan")] * 2


def hoc(df, nhan, so_bootstrap=1000):
    """Hoc LR va XGB. Tra dict model (luu duoc bang luu())."""
    y = pd.to_numeric(pd.Series(nhan).reset_index(drop=True), errors="coerce")
    giu = y.isin([0, 1]).to_numpy()
    df, y = df.reset_index(drop=True)[giu].reset_index(drop=True), y[giu].astype(int).to_numpy()
    X = ma_tran(df).to_numpy()
    uid = df["user_id"].astype(str).to_numpy()
    t = chia_theo_nguoi(uid)
    tr, va, te = t == "train", t == "val", t == "test"
    if min(y[tr].sum(), y[va].sum(), y[te].sum()) == 0:
        raise ValueError("train / val / test phai co it nhat 1 review gia moi phan")
    ra = {"cot": COT_VAO, "model": {}, "nguong": {},
          "bao_cao": {"ngay": datetime.date.today().isoformat(), "so_review": int(len(y)), "so_gia": int(y.sum()),
                      "so_nguoi": int(len(np.unique(uid))), "ti_le_nen_test": float(y[te].mean())}}
    for loai, luoi in LUOI.items():
        thu = []
        for ts in luoi:
            m = _model(loai, ts, y[tr]).fit(X[tr], y[tr])
            thu.append((float(average_precision_score(y[va], m.predict_proba(X[va])[:, 1])), ts, m))
        ap, ts, m = max(thu, key=lambda x: x[0])
        p = m.predict_proba(X)[:, 1]
        ng = chon_nguong(y[va], p[va])
        test = chi_so(y[te], p[te], ng)
        test["pr_auc_ci95"] = _ci_pr_auc(y[te], p[te], uid[te], so_bootstrap) if so_bootstrap else None
        ra["model"][loai], ra["nguong"][loai] = m, ng
        ra["bao_cao"][loai] = {"tham_so": ts, "nguong": ng, "pr_auc_val_theo_luoi": [[x[1], x[0]] for x in thu],
                               "val": chi_so(y[va], p[va], ng), "test": test}
    return ra


def cham(df, m):
    X = ma_tran(df).to_numpy()
    ra = pd.DataFrame(index=df.index)
    for k in ("lr", "xgb"):
        ra[f"diem_{k}"] = m["model"][k].predict_proba(X)[:, 1]
    for k in ("lr", "xgb"):
        ra[f"co_{k}"] = ra[f"diem_{k}"] >= m["nguong"][k]
    return ra


def luu(m, duong_dan):
    joblib.dump(m, duong_dan)


def nap(duong_dan):
    return joblib.load(duong_dan)
