# -*- coding: utf-8 -*-
"""Chay GHEP 2 nhanh tren 1 file review: text (ViSoBERT) -> hanh vi cua dung nguoi viet
(5 chi so, model da khu trung) -> ngu canh san pham -> bang quyet dinh.

    ..\\text\\.venv\\Scripts\\python chay_ket_hop.py vi_du_dau_vao.csv ket_qua

Dau vao CSV (UTF-8): user_id, product_id, rating (1-5), thoi_gian ("YYYY-MM-DD HH:MM"),
da_mua (True/False, tuy chon), comment (tieng Viet).
Dau ra: <thu_muc_ra>/ket_qua_tung_review.csv, ket_qua_theo_nguoi_dung.csv, ket_qua_theo_san_pham.csv."""
import json
import math
import os
import shutil
import sys
import tempfile

GOC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(GOC, "ma_nguon"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ket_hop_3_tang import NGUONG_XEP_HANG, quyet_dinh, trang_thai_hanh_vi, vung_dong_dap  # noqa: E402
from nhanh_san_pham import tinh_nhanh_san_pham  # noqa: E402
from pass_a_thoigian import chay_pass_a  # noqa: E402
from pass_b_gop_user import chay_pass_b  # noqa: E402
from tin_hieu_ngay import cung_1_ngay_lich  # noqa: E402
from tin_hieu_khoang import NGAY_TOI_THIEU_KHOANG, khoang_hoat_dong_lich, khoang_ngan  # noqa: E402
from tin_hieu_mang import co_mang_tuong_doi, degree_san_pham  # noqa: E402
from tin_hieu_nhom import cau_ket, chep_noi_dung  # noqa: E402
from tin_hieu_som import som_cuc_doan_lech  # noqa: E402

MO_HINH = os.path.join(GOC, "mo_hinh")
MODEL_TEXT = os.path.join(MO_HINH, "text_visobert")
MODEL_HANH_VI = os.path.join(MO_HINH, "hanh_vi_khu_trung.pkl")
# Quyet dinh hoc duoc (bao_cao/PLAN_quyet_dinh_hoc.md): co file -> quyet dinh chinh theo XGBoost; chua co -> bang dat tay
MODEL_QUYET_DINH = os.path.join(MO_HINH, "quyet_dinh_hoc.joblib")
CO_CO = ("rat_nghi", "can_xem", "nghi_viet_kheo", "review_xau")     # muc bang dat tay duoc gui di
THAM_CHIEU = os.path.join(MO_HINH, "tham_chieu_hanh_vi.npz")
# v5 3a (data/yelpzip/nguong/v5/p1.json): moc nho nhat dat ca SP nua A lan nua B tren YelpZip (v4 dung 60)
NGAY_TOI_THIEU_BUNG_NO = 270

# Chi so hanh vi: neo giong gan_nhan.LOAI_NHAN; vai tro theo ket qua kiem chung tren YelpZip
# (bao_cao/BAO_CAO_KET_HOP.md). T_ring bo: can so tap san pham giua nguoi dung ca san.
CHI_SO = {
    "T_burst": {"neo": ["B_burst_2day_ti_le", "B_burst_7day_ti_le", "B_gap_cv"],
                "ten": "dang don dap", "vai_tro": "quyet_dinh", "tin_cay": "da kiem chung"},
    # v6 (bao_cao/KIEM_CHUNG_V6.md, Hollenbeck + Amazon 2018): 4 chi so duoi khong dat 'quyet_dinh' hay 'theo_doi'
    "T_promoter": {"neo": ["B_pos_dev_rate", "B_promoter_dev"],
                   "ten": "khen qua muc", "vai_tro": "bao_cao", "tin_cay": "v6: khong co tin hieu (lift ~1)"},
    "T_demoter": {"neo": ["B_neg_dev_rate", "B_demoter_dev"],
                  "ten": "che qua muc", "vai_tro": "bao_cao", "tin_cay": "v6: yeu (lift <= 1,4)"},
    "T_unverified": {"neo": ["A_unverified_rate"],
                     "ten": "chua mua ma review", "vai_tro": "bao_cao",
                     "tin_cay": "v6: nguoc huong voi review gia kieu hoan tien"},
    "T_variant_spam": {"neo": ["B_burst_prod_lap", "B_variant_rate"],
                       "ten": "lap tren bien the", "vai_tro": "bao_cao", "tin_cay": "v6: khong co tin hieu"},
}
# v7 Q4: tat muc 'theo_doi' cua khen qua muc (v6: Hollenbeck L2 lift ~1,0; Amazon 2018 L4 1,1)
KHEN_THEO_DOI = False
# v12 (nhanh thu): False = loai 'chi noi ve shop' cua model text khong tinh la spam khi quyet dinh, chi ghi vao ly do
SHOP_LA_SPAM = False
# v13 Tiki (bao_cao/PLAN_tiki_gan_nhan.md, user dong y 2026-11-17): False = lop 'khong lien quan' (review ngan
# kieu 'Tot', 'Ok') khong tinh la spam khi quyet dinh; chi con P(review gia)
KHONG_LIEN_QUAN_LA_SPAM = False
# v13 (bao_cao/KIEM_CHUNG_V13.md): True = dung diem dong dap ban E1a (bo B_gap_cv) thay E1b. Mac dinh tat, cho user quyet.
DUNG_E1A = False
THAM_CHIEU_E1A = os.path.join(MO_HINH, "tc_burst_E1a.npz")
# v13 vong 2 (bao_cao/KIEM_CHUNG_V13.md muc 8.1, user chon 2026-11-06): "E1b bu" - neo B_gap_cv con duoc hang 1,0 khi MOI
# review nam trong 7 ngay (dot dang deu moi ngay 1 cai, truoc day lot: 0,80). YelpZip gan nhu y het E1b; doi chung
# khong len diem. False = E1b nhu v5. Phan bo diem proxy: tc_burst_E1b_bu.npz (1001 phan vi, 1,85 trieu user Electronics).
DUNG_E1B_BU = True
THAM_CHIEU_E1B_BU = os.path.join(MO_HINH, "tc_burst_E1b_bu.npz")
# v13 vong 2 muc 8.2 (user chon): review 'binh_thuong' cua nguoi >= 5 review che lech qua muc (T_demoter >= 0,95)
# -> muc 'kiem_tra_sau' (uu tien thap nhat, khong tu gui di). YelpZip phan bat them: bi loc 4,7 % so voi nen 1,1 %
# (lift 4,19 ca 2 nua) nhung thap hon 8,4 % cua review dang gui di. Can cot diem_tb_sp + so_danh_gia_sp, khong co -> khong ap.
CHE_KIEM_TRA_SAU = True
MOC_CHE_KIEM_TRA_SAU = 0.95
# v13c muc 11b (user chon): nguoi CHI 1 review trong file, review chua gui di (binh_thuong / chua_du_du_lieu), review
# som (7 thang dau cua SP) VA 1 / 5 sao VA lech hang so voi review khac cua SP -> 'kiem_tra_sau'. Can file >= 365 ngay
# (file ngan thi moi review deu 'som'). YelpZip: ~210 review / nua, bi loc 39-47 %; chua dat quy tac (nua B lift 1,997).
SOM_CUC_DOAN_KIEM_TRA_SAU = True
# v13 muc 7.4 (user chon): SP co nhieu nguoi viet chung (He PNAS 2022, khu do pho bien) -> CHI ghi ly do.
# Dung tren Hollenbeck (lift 2,6), khong dung tren Yelp (0,9) va nguoc tren Amazon 2018 (0,7) -> khong doi muc.
# v13b (PLAN_v13b, quy tac dat truoc): ghi tren review chi khi review co ly do bi loc nhieu hon -> YelpZip KHONG (10,8 %
# so voi 13,8 %, ly do o 23 % review) -> chi ghi o ket_qua_theo_san_pham.csv. True = ghi them tren tung review.
MANG_SP_GHI_LY_DO = False
# Gan nhu moi review 'da mua' (san chi cho nguoi mua danh gia) -> cot khong phan biet duoc gi
NGUONG_DA_MUA_GAN_HET = 0.99


def xep_hang_tham_chieu(diem, phan_vi):
    """Vi tri (0..1) cua diem trong phan bo tham chieu (1,85 trieu user Electronics da khu
    trung), de 'top 10 %' co nghia ca khi file dau vao chi co vai nguoi."""
    diem = np.asarray(diem, dtype=float)
    # diem giua trai/phai: gia tri trung nhau (vd rat nhieu user co ti le burst = 0) nhan
    # hang trung binh, giong rank(pct=True) khi gan nhan
    ra = (np.searchsorted(phan_vi, diem, side="left")
          + np.searchsorted(phan_vi, diem, side="right")) / (2 * len(phan_vi))
    return np.where(np.isnan(diem), np.nan, np.clip(ra, 0.0, 1.0))


def xep_hang_chi_so(dac_trung, tc, loai):
    """Diem proxy cua 1 loai (cong thuc gan nhan: 0,5 * trung binh + 0,5 * max hang cac neo)
    nhung hang tinh SO VOI Electronics thay vi trong file dau vao, roi dat vi tri cua diem do
    trong phan bo diem proxy Electronics. Model bi cam nhin neo (chong ro ri) va dac trung boi
    canh san (do pho bien SP...) bi lech khi file nho, nen quyet dinh dua tren diem proxy."""
    if loai == "T_burst" and DUNG_E1A:
        tc_a = np.load(THAM_CHIEU_E1A)
        R = np.column_stack([xep_hang_tham_chieu(dac_trung[c].to_numpy(dtype=float), tc_a[c])
                             for c in CHI_SO[loai]["neo"][:2]])
        R = np.where(np.isnan(R), 1.0, R)
        return xep_hang_tham_chieu(0.5 * R.mean(axis=1) + 0.5 * R.max(axis=1), tc_a["proxy"])
    R = np.column_stack([xep_hang_tham_chieu(dac_trung[c].to_numpy(dtype=float), tc[c])
                         for c in CHI_SO[loai]["neo"]])
    R = np.where(np.isnan(R), 1.0, R)   # rank(na_option="bottom") khi gan nhan
    if loai == "T_burst":
        # v5 E1b (data/yelpzip/nguong/v5/e1.json): moi khoang cach < 1 ngay -> B_gap_cv ~ 0 bi xep 'deu dan nhat';
        # dat hang 1,0 o neo nay. Phan bo T_burst_diem_proxy trong THAM_CHIEU tinh lai theo cung quy tac.
        j = CHI_SO[loai]["neo"].index("B_gap_cv")
        bu = dac_trung["B_longest_gap"].to_numpy(dtype=float) < 1.0
        if DUNG_E1B_BU:   # v13: ca dot deu moi ngay 1 cai (moi review trong 7 ngay)
            bu = bu | (dac_trung["B_burst_7day_ti_le"].to_numpy(dtype=float) >= 1.0)
        R[:, j] = np.where(bu, 1.0, R[:, j])
        diem = 0.5 * R.mean(axis=1) + 0.5 * R.max(axis=1)
        pv = np.load(THAM_CHIEU_E1B_BU)["T_burst_diem_proxy"] if DUNG_E1B_BU else tc[f"{loai}_diem_proxy"]
        return xep_hang_tham_chieu(diem, pv)
    diem = 0.5 * R.mean(axis=1) + 0.5 * R.max(axis=1)
    return xep_hang_tham_chieu(diem, tc[f"{loai}_diem_proxy"])


def ap_dung_theo_doi(muc, xh_promoter):
    """Review ket luan 'binh_thuong' nhung nguoi viet lot top 10 % (NGUONG_XEP_HANG) khen qua muc -> 'theo_doi'
    (YelpZip: 3,9 % bi loc so voi 1,5 %). Khong doi cac muc khac."""
    if muc == "binh_thuong" and not (xh_promoter is None or math.isnan(xh_promoter)) \
            and xh_promoter >= NGUONG_XEP_HANG:
        return "theo_doi"
    return muc


def canh_bao_da_mua(df):
    """In canh bao khi > 99 % review 'da mua' (tra ve True neu canh bao)."""
    if "da_mua" in df and df["da_mua"].astype(bool).mean() > NGUONG_DA_MUA_GAN_HET:
        print(f"Hon {NGUONG_DA_MUA_GAN_HET:.0%} review 'da mua': cot da_mua gan nhu khong phan biet duoc gi "
              "(v6: review gia kieu hoan tien van la 'da mua')")
        return True
    return False


def _sang_jsonl(df, duong_dan):
    ts = pd.to_datetime(df["thoi_gian"])
    ms = ((ts - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).to_numpy()
    da_mua = df["da_mua"] if "da_mua" in df else pd.Series(True, index=df.index)
    with open(duong_dan, "w", encoding="utf-8") as f:
        for i, r in enumerate(df.itertuples(index=False)):
            f.write(json.dumps({"user_id": str(r.user_id), "parent_asin": str(r.product_id),
                                "rating": float(r.rating), "timestamp": int(ms[i]), "helpful_vote": 0,
                                "verified_purchase": bool(da_mua.iloc[i]), "text": str(r.comment),
                                "title": f"r{i}", "images": []}, ensure_ascii=False) + "\n")


def bo_sung_boi_canh_san(duong_dan_pass_a, df, shrink_v=10.0, min_prod_reviews=10):
    """Do lech so voi dam dong can SP co >= 10 review TRUOC do; file nho gan nhu khong co.
    Neu dau vao co diem_tb_sp + so_danh_gia_sp (cong khai tren san), tinh lai do lech cua tung
    review theo dung cong thuc Pass A (dac_trung_thoigian.tinh_lech_pointintime_mang) voi diem
    trung binh cua san. Tra ve so review 'du moc' cua moi user."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pass_a_thoigian import bam_tieu_de
    t = pq.read_table(duong_dan_pass_a)
    if {"diem_tb_sp", "so_danh_gia_sp"} <= set(df.columns):
        # moi review co title 'r<i>' duy nhat (xem _sang_jsonl) -> hash tro ve dong dau vao
        theo_hash = {bam_tieu_de(f"r{i}"): i for i in range(len(df))}
        i_vao = np.array([theo_hash[h] for h in t.column("title_hash").to_pylist()])
        tb = df["diem_tb_sp"].to_numpy(dtype=float)[i_vao]
        n = df["so_danh_gia_sp"].to_numpy(dtype=float)[i_vao]
        r = t.column("rating").to_numpy()
        g = float(r.mean())
        co = ~np.isnan(tb) & ~np.isnan(n) & (n >= min_prod_reviews)
        pmean = (n * tb + shrink_v * g) / (n + shrink_v)
        d = r - pmean
        dev = np.where(d > 0, d / ((5.0 - pmean) + 0.1), np.where(d < 0, -d / ((pmean - 1.0) + 0.1), 0.0))
        moi = {"dev_pointintime": np.where(co, dev, t.column("dev_pointintime").to_numpy()),
               "signed_pointintime": np.where(co, d, t.column("signed_pointintime").to_numpy()),
               "vi_tri_sp": np.where(co, n, t.column("vi_tri_sp").to_numpy()).astype(np.int64),
               "du_moc": co | t.column("du_moc").to_numpy(zero_copy_only=False)}
        for ten, mang in moi.items():
            t = t.set_column(t.schema.get_field_index(ten), ten, pa.array(mang, type=t.schema.field(ten).type))
        pq.write_table(t, duong_dan_pass_a)
    return pd.Series(t.column("du_moc").to_numpy(zero_copy_only=False)).groupby(
        t.column("user_id").to_pylist()).sum()


def tat_bung_no_file_ngan(sp, thoi_gian):
    """File ngan hon NGAY_TOI_THIEU_BUNG_NO ngay: SP nao co >= 5 review deu 'don vao 7 ngay' (ti le
    tap trung ~100 %) va gan nhu ai cung < 5 review trong file -> co bung no khong phan biet duoc
    chien dich voi ban hang binh thuong, nen tat. Tra ve so ngay file phu."""
    t = pd.to_datetime(thoi_gian)
    so_ngay = (t.max() - t.min()).days
    if so_ngay < NGAY_TOI_THIEU_BUNG_NO:
        sp["bung_no_tk_moi"] = False
        print(f"File chi phu {so_ngay} ngay < {NGAY_TOI_THIEU_BUNG_NO}: tat co bung no tai khoan moi")
    return so_ngay


def cham_hanh_vi(dac_trung, goi, tc):
    """Xep hang 5 chi so (xh_<loai>, 0..1 so voi Electronics) + diem model T_burst de tham khao
    (chi dang tin khi chay tren du lieu ca san)."""
    m = goi["models"]["T_burst"]
    X = dac_trung[m["features"]].replace([np.inf, -np.inf], np.nan)
    ra = pd.DataFrame({"user_id": dac_trung["user_id"],
                       "T_burst_diem_model": m["model"].predict_proba(X)[:, 1]})
    for loai in CHI_SO:
        ra[f"xh_{loai}"] = xep_hang_chi_so(dac_trung, tc, loai)
    ra["T_burst_xep_hang"] = ra["xh_T_burst"]
    return ra


def danh_dau_khong_do_duoc(hv, df):
    """Chi so khong co du lieu dau vao -> NaN ('khong do duoc') thay vi diem thap gia:
    - khong co cot da_mua: _sang_jsonl dien True cho moi review -> ti le chua mua = 0 o moi nguoi;
    - khong user nao review lap mot san pham: ti le bien the = 0 o moi nguoi (vd Yelp)."""
    hv = hv.copy()
    thong_bao = []
    if "da_mua" not in df:
        hv["xh_T_unverified"] = np.nan
        thong_bao.append("Khong co cot da_mua: chi so 'chua mua' khong do duoc")
    if not df.duplicated(["user_id", "product_id"]).any():
        hv["xh_T_variant_spam"] = np.nan
        thong_bao.append("Khong user nao review lap san pham: chi so bien the khong do duoc")
    return hv, thong_bao


def ap_dung_kiem_tra_sau(muc, xh_demoter, so_review):
    """Mang bool: review 'binh_thuong', nguoi >= 5 review, T_demoter >= MOC_CHE_KIEM_TRA_SAU (NaN -> khong ap)."""
    x = pd.to_numeric(pd.Series(list(xh_demoter)), errors="coerce").to_numpy(dtype=float)
    return (np.asarray(list(muc)) == "binh_thuong") & (np.asarray(list(so_review)) >= 5) & (np.nan_to_num(x, nan=-1.0) >= MOC_CHE_KIEM_TRA_SAU)


def ap_dung_som_cuc_doan(muc, so_review, co):
    """Mang bool: nguoi 1 review, muc chua gui di, co tin hieu som + cuc doan + lech."""
    muc = np.asarray(list(muc))
    return (np.isin(muc, ["binh_thuong", "chua_du_du_lieu"]) & (np.asarray(list(so_review)) == 1)
            & np.asarray(list(co), dtype=bool))


def chi_so_noi_bat(dong):
    """Liet ke chi so lot top 10 % (NGUONG_XEP_HANG), kem vai tro va muc tin cay - de doc, khong phai de tinh."""
    ra = [f"{c['ten']} {dong[f'xh_{l}']:.0%} ({c['vai_tro']}, {c['tin_cay']})"
          for l, c in CHI_SO.items()
          if pd.notna(dong[f"xh_{l}"]) and dong[f"xh_{l}"] >= NGUONG_XEP_HANG]
    return "; ".join(ra)


SO_REVIEW_MOI_PHAN = 5000   # cham text tung phan, luu sau moi phan -> bi dung giua chung thi chay tiep, it ton RAM


def cham_text_tung_phan(cau, thu_muc_tam, moi_phan=SO_REVIEW_MOI_PHAN):
    """Cham ViSoBERT tung phan, moi phan luu 1 file .npy; phan da co (cung noi dung) thi bo qua.
    chay() xoa thu_muc_tam sau khi ghi ket qua (bi dung o tang hanh vi thi lan sau khong phai cham lai text)."""
    import hashlib
    os.makedirs(thu_muc_tam, exist_ok=True)
    tok = model = thiet_bi = None
    phan = []
    so_phan = math.ceil(len(cau) / moi_phan)
    for k in range(so_phan):
        doan = cau[k * moi_phan:(k + 1) * moi_phan]
        ma = hashlib.md5("\x00".join(doan).encode("utf-8")).hexdigest()[:12]
        f = os.path.join(thu_muc_tam, f"phan_{k:05d}_{ma}.npy")
        if not os.path.exists(f):
            if model is None:
                from du_doan import nap_model, du_doan
                tok, model, thiet_bi = nap_model(MODEL_TEXT)
            np.save(f + ".tmp.npy", du_doan(doan, tok, model, thiet_bi))
            os.replace(f + ".tmp.npy", f)
            if so_phan > 1:
                print(f"text: xong phan {k + 1}/{so_phan}", flush=True)
        phan.append(np.load(f))
    return np.concatenate(phan)


def ap_quyet_dinh_hoc(df, duong_dan_model=None):
    """Them co_gui_di + nguon_quyet_dinh. Co model -> diem_lr/diem_xgb/co_lr/co_xgb, gui di theo XGBoost;
    khong co -> theo bang dat tay (muc in CO_CO), ket qua nhu cu."""
    duong_dan_model = duong_dan_model or MODEL_QUYET_DINH
    if not os.path.exists(duong_dan_model):
        print("Chua co model quyet dinh hoc (mo_hinh/quyet_dinh_hoc.joblib): dung bang dat tay. "
              "Hoc bang: python hoc_quyet_dinh.py <file co nhan>")
        df["co_gui_di"] = df["muc"].isin(CO_CO)
        df["nguon_quyet_dinh"] = "bang_tay"
        return df
    from quyet_dinh_hoc import cham, nap
    m = nap(duong_dan_model)
    d = cham(df, m)
    for c in d.columns:
        df[c] = d[c].to_numpy()
    df["co_gui_di"] = df["co_xgb"]
    df["nguon_quyet_dinh"] = "xgb"
    df["ly_do"] = df["ly_do"].astype(str) + "; XGB diem=" + df["diem_xgb"].round(2).astype(str) + \
        f" (nguong {m['nguong']['xgb']:.2f})"
    return df


def chay(duong_dan_csv, thu_muc_ra):
    os.makedirs(thu_muc_ra, exist_ok=True)
    df = pd.read_csv(duong_dan_csv)
    df["user_id"] = df["user_id"].astype(str)
    df["product_id"] = df["product_id"].astype(str)

    # Tang 1 - text: cham tung review
    # v13 (Tiki): review chi cham sao, khong co chu -> truoc day doc thanh "nan" va dua vao model.
    # Nay bo qua model: p_spam = 0, ten_lop = "khong_co_text"; chi xet hanh vi.
    df["comment"] = df["comment"].fillna("").astype(str)
    co_chu = df["comment"].str.strip().str.len().to_numpy() > 0
    xs = np.zeros((len(df), 4))
    xs[:, 0] = 1.0
    if co_chu.any():
        xs[co_chu] = cham_text_tung_phan(df.loc[co_chu, "comment"].tolist(), os.path.join(thu_muc_ra, "_text_tung_phan"))
    df["p_spam"] = 1 - xs[:, 0]
    df["ten_lop"] = np.where(co_chu, np.array(["khong_spam", "spam_1_review_gia", "spam_2_chi_noi_shop",
                                               "spam_3_khong_lien_quan"])[xs.argmax(1)], "khong_co_text")
    # v12 thu nghiem: review chi noi ve shop / giao hang khong tinh la spam khi quyet dinh (khach that van viet kieu nay);
    # p_spam giu nguyen de bao cao. Xem bao_cao/SHOP_V12.md
    for k in range(4):
        df[f"p_lop_{k}"] = xs[:, k]     # luu de lan sau doi quy tac khong phai chay lai model
    if SHOP_LA_SPAM:
        df["p_spam_quyet_dinh"] = df["p_spam"]
    else:
        df["p_spam_quyet_dinh"] = xs[:, 1] + (xs[:, 3] if KHONG_LIEN_QUAN_LA_SPAM else 0)

    # Tang 2 - hanh vi cua dung nguoi viet (can >= 5 review trong file)
    cot_hv = ["T_burst_diem_model", "T_burst_xep_hang"] + [f"xh_{l}" for l in CHI_SO]
    with tempfile.TemporaryDirectory() as tam:
        jl, pa_, idx, uf = (os.path.join(tam, f) for f in ("in.jsonl", "a.parquet", "i.parquet", "u.parquet"))
        _sang_jsonl(df, jl)
        chay_pass_a(jl, pa_, idx)
        so_du_moc = bo_sung_boi_canh_san(pa_, df)
        chay_pass_b(pa_, uf)
        dac_trung = pd.read_parquet(uf)
        if len(dac_trung):
            hv = cham_hanh_vi(dac_trung, joblib.load(MODEL_HANH_VI), np.load(THAM_CHIEU))
            # khong co review nao du boi canh SP -> khong do duoc lech so voi dam dong
            khong_bc = hv["user_id"].map(so_du_moc).fillna(0).to_numpy() == 0
            hv.loc[khong_bc, ["xh_T_promoter", "xh_T_demoter"]] = np.nan
            hv, thong_bao = danh_dau_khong_do_duoc(hv, df)
            for t in thong_bao:
                print(t)
        else:
            hv = pd.DataFrame({"user_id": pd.Series(dtype=str), **{c: pd.Series(dtype=float) for c in cot_hv}})
        # Tang 3 - san pham: bung no tai khoan moi + diem co trong so tin cay (chi giam trong so
        # nguoi bi coi la bat thuong, giong nguong cua bang quyet dinh)
        nghi = (hv["T_burst_xep_hang"] >= NGUONG_XEP_HANG).astype(float)
        sp = tinh_nhanh_san_pham(pa_, pd.DataFrame({"user_id": hv["user_id"], "diem_toi_da": nghi}))
        tat_bung_no_file_ngan(sp, df["thoi_gian"])
    df = df.merge(hv, on="user_id", how="left").merge(
        sp[["parent_asin", "bung_no_tk_moi", "nhan"]].rename(
            columns={"parent_asin": "product_id", "bung_no_tk_moi": "sp_bung_no_tk_moi", "nhan": "sp_nhan"}),
        on="product_id", how="left")

    # Moi review cua user trong 1 ngay lich (tin_hieu_ngay; muc theo so review trong file)
    df["cung_1_ngay"] = df["user_id"].map(cung_1_ngay_lich(df["user_id"], df["thoi_gian"])).fillna(False).astype(bool)
    df["so_review_file"] = df.groupby("user_id")["user_id"].transform("size")
    # Khoang hoat dong ngan (tin_hieu_khoang, E12); tat khi file ngan hon NGAY_TOI_THIEU_KHOANG
    df["khoang_ngay"] = df["user_id"].map(khoang_hoat_dong_lich(df["user_id"], df["thoi_gian"]))
    file_du_dai = (pd.to_datetime(df["thoi_gian"]).max() - pd.to_datetime(df["thoi_gian"]).min()).days >= NGAY_TOI_THIEU_KHOANG
    if not file_du_dai:
        print(f"File phu < {NGAY_TOI_THIEU_KHOANG} ngay: tat co khoang hoat dong ngan")
    df["khoang_ngan"] = [file_du_dai and khoang_ngan(k, n) for k, n in zip(df["khoang_ngay"], df["so_review_file"])]

    # Tin hieu nhom cho nguoi it review (tin_hieu_nhom, v7 Task 1b): chi vao quyet dinh neu ket_hop_3_tang bat
    df["chep_noi_dung"] = df["user_id"].map(chep_noi_dung(df["user_id"], df["comment"])).fillna(False).astype(bool)
    df["cau_ket"] = df["user_id"].map(cau_ket(df["user_id"], df["product_id"], df["thoi_gian"])).fillna(False).astype(bool)
    canh_bao_da_mua(df)

    # Bang quyet dinh (T_burst + cung 1 ngay + khoang ngan; nguoi moi them tin hieu nhom)
    kq = [quyet_dinh(p, trang_thai_hanh_vi(x, s), sp_bung_no=bool(b),
                     sp_nhan=n if isinstance(n, str) else None,
                     verified=bool(v) if "da_mua" in df else None, cung_1_ngay=c, so_review=s, khoang_ngan=kn,
                     chep_noi_dung=ch, cau_ket=ck)
          for p, x, b, n, v, c, s, kn, ch, ck in zip(
              df["p_spam_quyet_dinh"], df["T_burst_xep_hang"], df["sp_bung_no_tk_moi"], df["sp_nhan"],
              df.get("da_mua", pd.Series(True, index=df.index)), df["cung_1_ngay"], df["so_review_file"],
              df["khoang_ngan"], df["chep_noi_dung"], df["cau_ket"])]
    for k in ("muc", "hanh_dong", "ly_do"):
        df[k] = [r[k] for r in kq]
    if KHEN_THEO_DOI:
        theo_doi = [ap_dung_theo_doi(m, x) == "theo_doi" for m, x in zip(df["muc"], df["xh_T_promoter"])]
        df.loc[theo_doi, "muc"] = "theo_doi"
        df.loc[theo_doi, "hanh_dong"] = "theo doi tai khoan, chua xu ly review"
        df.loc[theo_doi, "ly_do"] = df.loc[theo_doi, "ly_do"] + "; nguoi viet khen qua muc (top 10 %)"

    if CHE_KIEM_TRA_SAU:
        ks = ap_dung_kiem_tra_sau(df["muc"], df["xh_T_demoter"], df["so_review_file"])
        df.loc[ks, "muc"] = "kiem_tra_sau"
        df.loc[ks, "hanh_dong"] = "xem sau cung, uu tien thap nhat (khong tu gui di)"
        df.loc[ks, "ly_do"] = df.loc[ks, "ly_do"] + "; nguoi viet che lech qua muc (top 5 %)"
    # v13b: tin hieu mang SP luon tinh (bang theo san pham); MANG_SP_GHI_LY_DO = co ghi them tren tung review khong
    df["sp_mang_nhieu_nguoi_chung"] = df["product_id"].map(co_mang_tuong_doi(df["product_id"], df["user_id"])).fillna(False).astype(bool)
    if SOM_CUC_DOAN_KIEM_TRA_SAU and file_du_dai:
        sc = ap_dung_som_cuc_doan(df["muc"], df["so_review_file"],
                                  som_cuc_doan_lech(df["product_id"], df["thoi_gian"], df["rating"]))
        df.loc[sc, "muc"] = "kiem_tra_sau"
        df.loc[sc, "hanh_dong"] = "xem sau cung, uu tien thap nhat (khong tu gui di)"
        df.loc[sc, "ly_do"] = df.loc[sc, "ly_do"] + "; tai khoan 1 review: review som, sao cuc doan va lech han so voi nguoi khac"
    if MANG_SP_GHI_LY_DO:
        m = df["sp_mang_nhieu_nguoi_chung"].to_numpy()
        df.loc[m, "ly_do"] = df.loc[m, "ly_do"] + "; SP co nhieu nguoi viet chung voi SP khac (mang SP, chi tham khao)"

    shop = (df["ten_lop"] == "spam_2_chi_noi_shop").to_numpy()
    df.loc[shop, "ly_do"] = df.loc[shop, "ly_do"] + "; review chi noi ve shop / giao hang (ghi chu)"

    # v9: nhan vung don dap + 2 cot trong cho nguoi kiem duyet (danh_gia_kiem_duyet.py doc lai de chinh vung)
    df["vung_dong_dap"] = [vung_dong_dap(x) for x in df["T_burst_xep_hang"]]
    v10 = (df["vung_dong_dap"] == "top_5_10").to_numpy()
    df.loc[v10, "ly_do"] = df.loc[v10, "ly_do"] + "; don dap vung 10 (top 5-10 %)"
    ap_quyet_dinh_hoc(df)
    df["kiem_duyet_ket_luan"] = ""      # nguoi kiem duyet dien: dung / sai
    df["kiem_duyet_ghi_chu"] = ""

    theo_user = df.groupby("user_id").agg(
        so_review=("comment", "size"), ti_le_text_spam=("p_spam_quyet_dinh", lambda s: float((s >= 0.5).mean())),
        **{f"xh_{l}": (f"xh_{l}", "first") for l in CHI_SO},
        T_burst_diem_model=("T_burst_diem_model", "first"),
        muc_cao_nhat=("muc", lambda s: max(s, key=_THU_TU.get)),
        vung_dong_dap=("vung_dong_dap", "first")).reset_index()
    theo_user["T_burst_xep_hang"] = theo_user["xh_T_burst"]
    theo_user["chi_so_noi_bat"] = theo_user.apply(chi_so_noi_bat, axis=1)
    theo_sp = bang_theo_san_pham(df)
    df.to_csv(os.path.join(thu_muc_ra, "ket_qua_tung_review.csv"), index=False, encoding="utf-8-sig")
    shutil.rmtree(os.path.join(thu_muc_ra, "_text_tung_phan"), ignore_errors=True)
    theo_sp.to_csv(os.path.join(thu_muc_ra, "ket_qua_theo_san_pham.csv"), index=False, encoding="utf-8-sig")
    theo_user.to_csv(os.path.join(thu_muc_ra, "ket_qua_theo_nguoi_dung.csv"), index=False, encoding="utf-8-sig")
    return df, theo_user


def bang_theo_san_pham(df):
    """v13b: 1 dong / SP - so review, so nguoi, bung no tai khoan moi, mang SP (degree + co so voi SP cung do pho bien),
    so review bi gui di. Chi de doc; khong doi muc review."""
    deg = degree_san_pham(df["product_id"], df["user_id"])
    gui = df["co_gui_di"] if "co_gui_di" in df else df["muc"].isin(CO_CO)
    sp = df.assign(_gui=gui).groupby("product_id").agg(
        so_review=("user_id", "size"), so_nguoi=("user_id", "nunique"), so_review_gui_di=("_gui", "sum"),
        sp_bung_no_tk_moi=("sp_bung_no_tk_moi", lambda s: bool(s.fillna(False).astype(bool).any())),
        sp_mang_nhieu_nguoi_chung=("sp_mang_nhieu_nguoi_chung", "first")).reset_index()
    sp["mang_degree"] = sp["product_id"].astype(str).map(deg).fillna(0).astype(int)
    return sp.sort_values(["sp_mang_nhieu_nguoi_chung", "mang_degree"], ascending=False)


_THU_TU = {"binh_thuong": 0, "kiem_tra_sau": 0.5, "theo_doi": 1, "chua_du_du_lieu": 1, "kiem_tra_lai": 1.5, "review_xau": 2,
           "nghi_viet_kheo": 3, "can_xem": 3, "rat_nghi": 4}


if __name__ == "__main__":
    review, user = chay(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ket_qua")
    pd.set_option("display.width", 250)
    print(user[["user_id", "so_review", "ti_le_text_spam"] + [f"xh_{l}" for l in CHI_SO]
               + ["muc_cao_nhat"]].round(3).to_string(index=False))
    print()
    print(user[["user_id", "chi_so_noi_bat"]].to_string(index=False))
    print()
    print(review[["user_id", "product_id", "comment", "p_spam", "sp_bung_no_tk_moi", "muc"]]
          .to_string(index=False, max_colwidth=45))
