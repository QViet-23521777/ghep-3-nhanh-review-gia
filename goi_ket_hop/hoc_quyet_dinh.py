"""Hoc LR + XGBoost thay bang quyet dinh dat tay (bao_cao/PLAN_quyet_dinh_hoc.md).

Dau vao: ket_qua_tung_review.csv cua goi + mot cot nhan (1 = gia, 0 = that; khac -> bo qua).
    python hoc_quyet_dinh.py ket_qua/ket_qua_tung_review_co_nhan.csv --cot_nhan nhan
Ra: mo_hinh/quyet_dinh_hoc.joblib (goi tu dung khi chay) + mo_hinh/quyet_dinh_hoc.json (bao cao)."""
import argparse
import json
import os
import sys

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "ma_nguon"))

import pandas as pd  # noqa: E402

from quyet_dinh_hoc import hoc, luu  # noqa: E402

MO_HINH = os.path.join(GOC, "mo_hinh")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--cot_nhan", default="nhan")
    ap.add_argument("--ra", default=os.path.join(MO_HINH, "quyet_dinh_hoc.joblib"))
    a = ap.parse_args()
    df = pd.read_csv(a.csv, low_memory=False)
    df["user_id"] = df["user_id"].astype(str)
    m = hoc(df, df[a.cot_nhan])
    bc = m["bao_cao"] | {"nguon": os.path.abspath(a.csv), "cot_nhan": a.cot_nhan}
    print(f"{bc['so_review']} review co nhan, {bc['so_gia']} gia, {bc['so_nguoi']} nguoi")
    print(f"so review gia: val {bc['xgb']['val']['so_gia']}, test {bc['xgb']['test']['so_gia']} "
          "- khoang tin cay pr_auc_ci95 cang rong thi model cang kem tin cay")
    for k in ("lr", "xgb"):
        t = bc[k]["test"]
        print(f"{k:4s} {bc[k]['tham_so']}  test PR-AUC {t['pr_auc']:.3f} {t['pr_auc_ci95']}  P {t['precision']:.3f}  "
              f"R {t['recall']:.3f}  F1 {t['f1']:.3f}  gan co {t['ti_le_gan_co']:.1%}  (nen {bc['ti_le_nen_test']:.1%})")
    luu(m, a.ra)
    with open(os.path.splitext(a.ra)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(bc, f, ensure_ascii=False, indent=1)
    print("da luu", a.ra)


if __name__ == "__main__":
    main()
