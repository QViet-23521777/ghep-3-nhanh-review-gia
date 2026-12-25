# -*- coding: utf-8 -*-
"""Luat ket hop co dinh (khong hoc tu du lieu - khong co nhan chung cho 3 nhanh).
Tang 1 text (p_spam cua review) -> tang 2 hanh vi (xep_hang cua user) -> tang 3 quyet dinh,
nguoi moi dung them ngu canh san pham + verified_purchase."""
import math

from tin_hieu_ngay import muc_cho

NGUONG_TEXT = 0.5
# top 10 % (v8, user chon 2026-10-31 de giam bo sot vi co chi gui nguoi kiem duyet; v4 the 4: 5 % va 10 % hoa nhau;
# v8 T1 YelpZip nguoi >= 5 review: do phu nhom bi gan co 68,2 -> 70,6 %, do chinh xac 8,8 -> 8,3 %). Truoc v8: 0,95.
NGUONG_XEP_HANG = 0.90
# v9 (bao_cao/HAI_VUNG_V9.md): chia co don dap thanh vung 5 (>= 0,95) va vung 10 (0,90-0,95). YelpZip: vung 10 lift 3,4-3,7
# (cap review), phan bat them 2,8-3,3 -> dat quy tac -> cung muc voi vung 5. False = vung 10 thanh muc 'kiem_tra_lai'
# (goi nguoi kiem duyet, uu tien thap); danh_gia_kiem_duyet.py de xuat doi khi co nhan cua nguoi kiem duyet.
NGUONG_XEP_HANG_CAO = 0.95
VUNG_10_GIONG_VUNG_5 = True


def vung_dong_dap(xep_hang):
    """'top_5' / 'top_5_10' / '' (khong co hoac chua du du lieu) - nhan de nguoi kiem duyet loc va cham lai."""
    if xep_hang is None or math.isnan(float(xep_hang)) or xep_hang < NGUONG_XEP_HANG:
        return ""
    return "top_5" if xep_hang >= NGUONG_XEP_HANG_CAO else "top_5_10"

# Nguoi < 5 review (v7, bao_cao/PLAN_v7_cai_tien.md quy tac Q1-Q3; ket qua bao_cao/CAI_TIEN_V7.md):
# - v6 (KIEM_CHUNG_V6.md): chua mua nguoc huong voi review gia kieu hoan tien, co bung no SP bat 2-10 % tan cong cai
#   -> hai tin hieu YEU nay khong tu day muc; True = cach cu truoc v7 (dem nhu tin hieu manh), chi de so sanh.
TIN_HIEU_YEU_LA_QUYET_DINH = False
# Q3: tin hieu yeu chi nang 'can_xem' -> 'rat_nghi' khi da co tin hieu manh (YelpZip: 46/36 review doi muc, do chinh
# xac 'rat_nghi' khong giam o nua A/B; data/v7/danh_gia_yelp.json)
TIN_HIEU_YEU_NANG_MUC = True
# Q2: tin hieu nhom (tin_hieu_nhom.py) duoc dem vao quyet dinh. YelpZip nguoi < 5 review: chep noi dung lift 2,41
# [2,10-2,74] ca 2 nua -> bat; cau ket 1,7 (< 2) -> chi ghi ly do
TIN_HIEU_NHOM_QUYET_DINH = {"chep_noi_dung": True, "cau_ket": False}


# v13 (bao_cao/KIEM_CHUNG_V13.md muc 7.3): True = moc theo nhom - nguoi >= SO_REVIEW_MOC_CAO review chi bi co don dap
# khi >= NGUONG_XEP_HANG_CAO (0,95); nguoi 5-9 review giu 0,90. YelpZip (chi mo ta, y nghi ra sau khi xem so): nua A
# 32.581 co, chinh xac 8,66 %, phu 70,22 % (0,90: 33.936 / 8,35 % / 70,57 %). Chua kiem tren du lieu chua xem -> tat.
MOC_THEO_NHOM = False
SO_REVIEW_MOC_CAO = 10


def trang_thai_hanh_vi(xep_hang, so_review=None):
    # float(): bat ca NaN kieu numpy (np.float32 khong phai float cua Python)
    if xep_hang is None or math.isnan(float(xep_hang)):
        return "chua_du_du_lieu"
    if xep_hang >= NGUONG_XEP_HANG_CAO:
        return "bat_thuong"
    if MOC_THEO_NHOM and so_review is not None and so_review >= SO_REVIEW_MOC_CAO:
        return "binh_thuong"
    if xep_hang >= NGUONG_XEP_HANG:
        return "bat_thuong" if VUNG_10_GIONG_VUNG_5 else "nghi_nhe"
    return "binh_thuong"


_BANG = {
    # vung 10 khi VUNG_10_GIONG_VUNG_5 = False
    (True, "nghi_nhe"): ("review_xau", "chi an review (don dap vung 10)"),
    (False, "nghi_nhe"): ("kiem_tra_lai", "gui nguoi kiem duyet xem lai (uu tien thap)"),
    (True, "bat_thuong"): ("rat_nghi", "an review + kiem tra tai khoan (uu tien)"),
    (True, "binh_thuong"): ("review_xau", "chi an review"),
    (False, "bat_thuong"): ("nghi_viet_kheo", "gui nguoi kiem duyet"),
    (False, "binh_thuong"): ("binh_thuong", "cho qua"),
    # user >= 5 review: moi review trong 1 ngay lich (tin_hieu_ngay) hoac khoang hoat dong ngan (tin_hieu_khoang)
    (True, "rat_bat_thuong"): ("rat_nghi", "an review + kiem tra tai khoan (uu tien)"),
    (False, "rat_bat_thuong"): ("nghi_viet_kheo", "gui nguoi kiem duyet (uu tien)"),
}


def quyet_dinh(p_spam, hanh_vi, sp_bung_no=False, sp_nhan=None, verified=None, cung_1_ngay=False, so_review=None,
               khoang_ngan=False, chep_noi_dung=False, cau_ket=False):
    text_spam = p_spam >= NGUONG_TEXT
    ly_do = [f"text p_spam={p_spam:.2f}", f"hanh vi={hanh_vi}"]
    muc_ngay = muc_cho(so_review) if cung_1_ngay else None
    if muc_ngay:
        ly_do.append(f"moi review trong 1 ngay ({muc_ngay})")
    if khoang_ngan:
        ly_do.append("khoang hoat dong ngan (rat_nghi)")
    # cung 1 ngay va khoang ngan cung do do thoi gian -> tinh la MOT tin hieu
    thoi_gian_rat_nghi = muc_ngay == "rat_nghi" or bool(khoang_ngan)
    if sp_nhan in ("bi_bom", "bi_dim"):
        ly_do.append(f"san pham {sp_nhan}")
    if hanh_vi != "chua_du_du_lieu":
        muc, hanh_dong = _BANG[(text_spam, "rat_bat_thuong" if thoi_gian_rat_nghi else hanh_vi)]
    else:
        yeu = int(bool(sp_bung_no)) + int(verified is False)
        nhom = {"chep_noi_dung": bool(chep_noi_dung), "cau_ket": bool(cau_ket)}
        manh = (int(text_spam) + int(thoi_gian_rat_nghi)
                + sum(int(v) for k, v in nhom.items() if TIN_HIEU_NHOM_QUYET_DINH[k]))
        if sp_bung_no:
            ly_do.append("san pham dang bung no tai khoan moi (tham khao)")
        if verified is False:
            ly_do.append("chua mua hang (tham khao)")
        if nhom["chep_noi_dung"]:
            ly_do.append("noi dung gan giong review cua tai khoan khac")
        if nhom["cau_ket"]:
            ly_do.append("cung review >= 3 san pham voi mot tai khoan khac trong 3 ngay")
        tin_hieu = manh + yeu if TIN_HIEU_YEU_LA_QUYET_DINH else manh
        if tin_hieu >= 2 or (TIN_HIEU_YEU_NANG_MUC and manh >= 1 and yeu >= 1):
            muc, hanh_dong = "rat_nghi", "an review + gui kiem duyet"
        elif tin_hieu == 1 or muc_ngay == "can_xem":
            muc, hanh_dong = "can_xem", "gui nguoi kiem duyet"
        else:
            muc, hanh_dong = "chua_du_du_lieu", "cho qua, trong so thap trong diem san pham"
    return {"muc": muc, "hanh_dong": hanh_dong, "ly_do": "; ".join(ly_do)}
