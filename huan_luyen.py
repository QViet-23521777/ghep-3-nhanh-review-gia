# -*- coding: utf-8 -*-
"""Học lại model ghép (LR) từ bảng số đo có sẵn và in kết quả trên test.

    python huan_luyen.py

Đọc du_lieu/so_do_hollenbeck.parquet (37.264 review, 31 số đo, nhãn, phần train/val/test).
Chọn C theo PR-AUC trên val, ngưỡng theo F1 trên val, chỉ chấm test một lần. Ghi mo_hinh/ghep_lr.joblib."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "ma_nguon"))
from ghep import TAT_CA, tao_lr  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = pd.read_parquet(os.path.join(GOC, "du_lieu", "so_do_hollenbeck.parquet"))
    d = d[d.nhan >= 0]                                     # chỉ review có nhãn giả (1) / thật (0)
    tr, va, te = (d[d.phan == p] for p in ("train", "val", "test"))
    tot = None
    for C in (0.01, 0.1, 1, 10):
        m = tao_lr(C).fit(tr[TAT_CA], tr.nhan)
        ap = average_precision_score(va.nhan, m.predict_proba(va[TAT_CA])[:, 1])
        print(f"C={C:<5} PR-AUC val {ap:.4f}")
        if tot is None or ap > tot[2]:
            tot = (m, C, ap)
    m, C, ap = tot
    pr, rc, t = precision_recall_curve(va.nhan, m.predict_proba(va[TAT_CA])[:, 1])
    nguong = float(t[np.argmax(2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12))])
    s, y = m.predict_proba(te[TAT_CA])[:, 1], te.nhan.to_numpy()
    co = s >= nguong
    kq = {"C": C, "nguong": nguong, "pr_auc_val": float(ap), "pr_auc_test": float(average_precision_score(y, s)),
          "roc_auc_test": float(roc_auc_score(y, s)), "precision_test": float(y[co].mean()),
          "recall_test": float(co[y == 1].mean()), "so_review_test": len(te)}
    joblib.dump({"model": m, "cot": TAT_CA, "nguong": nguong}, os.path.join(GOC, "mo_hinh", "ghep_lr.joblib"))
    with open(os.path.join(GOC, "ket_qua", "ghep_lr.json"), "w", encoding="utf-8") as f:
        json.dump(kq, f, ensure_ascii=False, indent=1)
    print(json.dumps(kq, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
