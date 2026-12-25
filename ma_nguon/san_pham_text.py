# -*- coding: utf-8 -*-
"""Nhánh sản phẩm: đọc mọi comment của một sản phẩm, ra 7 số đo cho sản phẩm đó.

Ý tưởng: so điểm sao trung bình của MỌI review với điểm chỉ dựa vào review đáng tin (viết cụ thể, không chép,
chữ khớp với số sao). Điểm chung cao hơn hẳn điểm đáng tin -> sản phẩm có thể bị bơm.
"""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

NGUONG_LECH_SAO = 2.0      # |số sao - sao đoán từ chữ| >= 2 -> chữ không khớp sao
TU_TOI_DA_CHUNG = 8        # review <= 8 từ -> chung chung
TOI_THIEU_COMMENT = 20     # sản phẩm ít comment hơn thì không tính độ chênh
CO_LAI = 10                # kéo điểm đáng tin về trung bình của sản phẩm (tương đương 10 review)
SO_LAN_BOOTSTRAP = 200
HAT = 42
TU = re.compile(r"\w+", re.UNICODE)
TU_CHUNG = set("""
san pham sp hang tot dep rat ok oke okela oki on tuyet voi chat luong giao nhanh dong goi can than ky
shop tiki se ung ho mua lai lan sau hai long cam on gia re hop ly dung mo ta nhu hinh y chinh hang xin
dang tien nen moi nguoi thich qua lam nha nhe a va cung thay minh em da nhan duoc co la cua voi cho thi
nhung nay roi dung thu chuan auth real tam kha sieu cuc hoi vua ung xinh xiu diem sao good nice great very
thank thanks you love perfect fast ship shipper nhiet tinh than thien uy tin tuong yeu xung dong vs k ko
khong cam_on mn ah ak nhanh_chong chong ngon hay xuat sac 10 5 100 ca nhieu lam_luon luon nhat ne ha
sản phẩm hàng tốt đẹp rất ổn tuyệt vời chất lượng giao đóng gói cẩn thận kỹ kĩ sẽ ủng hộ lại lần hài lòng
cảm ơn giá rẻ hợp lý lí đúng mô tả như hình y chính hãng xịn đáng tiền nên mọi người thích quá lắm nhé ạ
và cũng thấy mình đã nhận được có là của với cho thì nhưng này rồi dùng thử chuẩn tạm khá siêu cực hơi vừa
ý ưng xỉu điểm nhiệt tình thân thiện uy tín tưởng yêu xứng đồng không chóng hay xuất sắc cả nhiều luôn
nhất nè hà ơi ok. mới đầu tiên còn
""".split())


class MoHinhDoanSao:
    """TF-IDF + Logistic Regression học trên comment Tiki: đọc chữ, đoán số sao (kỳ vọng 1-5)."""

    def __init__(self):
        self.vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_features=300_000,
                                   sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        self.lr = LogisticRegression(C=8.0, max_iter=2000)

    def hoc(self, comment, sao):
        self.lr.fit(self.vec.fit_transform(comment), np.asarray(sao))
        return self

    def doan(self, comment):
        return self.lr.predict_proba(self.vec.transform(comment)) @ self.lr.classes_.astype(float)


def _chuan_hoa(x):
    s = unicodedata.normalize("NFC", str(x)).lower().strip()
    k = " ".join(re.sub(r"[^\w\s]", " ", s).split())
    return k if k else s


def _do_chenh(sao, tin_cay):
    tb = sao.mean()
    return tb - (sao[tin_cay].sum() + CO_LAI * tb) / (tin_cay.sum() + CO_LAI)


def tinh(review, mo_hinh_sao):
    """review: bảng có review_id, product_id, rating, comment, ten_lop, chep_noi_dung (kết quả của goi_ket_hop).
    Trả về (số đo từng comment, số đo từng sản phẩm). Dòng không có chữ được bỏ qua."""
    t = review[review.comment.fillna("").astype(str).str.strip().ne("")].copy()
    t["comment"] = t.comment.astype(str)
    if t.empty:
        raise ValueError("Không có review nào có nội dung chữ")
    t["sao_nd"] = mo_hinh_sao.doan(t.comment)
    tu = t.comment.str.lower().map(TU.findall)
    t["chung_chung"] = (tu.map(len) <= TU_TOI_DA_CHUNG) | tu.map(lambda w: all(x in TU_CHUNG for x in w))
    t["co_lech_sao"] = (t.rating - t.sao_nd).abs() >= NGUONG_LECH_SAO
    t["co_che_lech"] = (t.rating <= 2) & ((t.ten_lop == "spam_2_chi_noi_shop") | (t.sao_nd >= 4))
    t["co_chep"] = t.chep_noi_dung.astype(str).eq("True")
    cu_the = t[~t.chung_chung].groupby("product_id").sao_nd.agg(sao_nd_cu_the="mean", n_cu_the="size")
    t = t.merge(cu_the, on="product_id", how="left")
    # khen 5 sao sơ sài trong khi người viết cụ thể (>= 5 người) chê
    t["co_khen_lo"] = (t.rating == 5) & t.chung_chung & (t.n_cu_the >= 5) & (t.sao_nd_cu_the < 4.0)
    t["bi_co"] = t[["co_lech_sao", "co_khen_lo", "co_che_lech", "co_chep"]].any(axis=1)
    t["tin_cay"] = ~t.chung_chung & ~t.bi_co
    t["kt"] = t.comment.map(_chuan_hoa)
    lap = t[t.rating == 5].groupby(["product_id", "kt"]).review_id.transform("size")
    t["co_khen_lap"] = lap.reindex(t.index).fillna(0) > 1

    rng = np.random.default_rng(HAT)
    dong = []
    for ma, x in t.groupby("product_id"):
        sao, tc = x.rating.to_numpy(float), x.tin_cay.to_numpy()
        chenh = ci_thap = np.nan
        if len(x) >= TOI_THIEU_COMMENT:
            chenh = _do_chenh(sao, tc)
            lay = rng.integers(0, len(x), size=(SO_LAN_BOOTSTRAP, len(x)))
            ci_thap = np.percentile([_do_chenh(sao[i], tc[i]) for i in lay], 2.5)
        dong.append({"product_id": ma, "so_comment": len(x), "chenh": chenh, "ci_thap": ci_thap,
                     "ti_le_co": x.bi_co.mean(), "ti_le_chung_chung": x.chung_chung.mean(),
                     "ti_le_khen_lap": x.co_khen_lap.mean()})
    p = pd.DataFrame(dong)
    p["muc_nghi"] = np.select([(p.chenh >= 0.5) & (p.ci_thap > 0), (p.chenh >= 0.3) & (p.ci_thap > 0)], [2, 1], 0)
    return t[["review_id", "sao_nd", "chung_chung", "co_lech_sao", "co_khen_lo", "co_che_lech", "co_khen_lap"]], p
