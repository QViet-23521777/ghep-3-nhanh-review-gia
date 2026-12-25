# -*- coding: utf-8 -*-
"""B3: co cho tung comment (lech_sao, khen_lo, che_lech, chep, spam) + chung_chung / cu_the."""
import re
import numpy as np
import pandas as pd
from pathlib import Path

THU = Path(r"D:\hanh_vi_v2\data\tiki\san_pham_text")
NGUONG_LECH = 2.0        # |sao cham - sao theo noi dung| >= 2
TU_TOI_DA_CHUNG = 8      # <= 8 tu -> chung chung
NGUONG_KHEN_LO = 4.0     # TB sao_nd cua comment cu the tren SP < 4
MIN_CU_THE_KHEN_LO = 5   # can >= 5 comment cu the de tinh moc tren

# tu khen / chung chung (viet tay, co va khong dau). Comment chi gom cac tu nay -> chung chung.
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
TU = re.compile(r"\w+", re.UNICODE)

t = pd.read_parquet(THU / "comment.parquet").merge(pd.read_parquet(THU / "sao_nd.parquet"), on="review_id")
tok = t.comment.str.lower().map(TU.findall)
t["so_tu_tach"] = tok.map(len)
t["chung_chung"] = (t.so_tu_tach <= TU_TOI_DA_CHUNG) | tok.map(lambda w: all(x in TU_CHUNG for x in w))
t["cu_the"] = ~t.chung_chung

t["co_spam"] = t.ten_lop.isin(["spam_1_review_gia", "spam_3_khong_lien_quan"])
t["co_lech_sao"] = (t.rating - t.sao_nd).abs() >= NGUONG_LECH
t["co_che_lech"] = (t.rating <= 2) & ((t.ten_lop == "spam_2_chi_noi_shop") | (t.sao_nd >= 4))
t["co_chep"] = t.chep_noi_dung.astype(bool)

ct = t[t.cu_the].groupby("product_id").sao_nd.agg(sao_nd_cu_the="mean", n_cu_the="size")
t = t.merge(ct, on="product_id", how="left")
moc = (t.n_cu_the >= MIN_CU_THE_KHEN_LO) & (t.sao_nd_cu_the < NGUONG_KHEN_LO)
t["co_khen_lo"] = (t.rating == 5) & t.chung_chung & moc

CO = ["co_lech_sao", "co_khen_lo", "co_che_lech", "co_chep", "co_spam"]
t["bi_co"] = t[CO].any(axis=1)
t["ly_do_co"] = t[CO].apply(lambda r: ",".join(c[3:] for c in CO if r[c]), axis=1)
t.drop(columns=["co_text"]).to_parquet(THU / "comment_co.parquet", index=False)

print(f"comment {len(t):,} | chung chung {t.chung_chung.mean():.1%} | cu the {t.cu_the.mean():.1%}")
for c in CO + ["bi_co"]:
    print(f"  {c:12s} {t[c].sum():>7,}  {t[c].mean():.2%}")
print("sao TB: chung chung %.2f | cu the %.2f" % (t[t.chung_chung].rating.mean(), t[t.cu_the].rating.mean()))
