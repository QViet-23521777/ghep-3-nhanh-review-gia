import itertools
import os, sys
import numpy as np
import pytest
GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [GOC, os.path.join(GOC, "ma_nguon")]
from tin_hieu_nhom import bo_shingle, chep_noi_dung, _TU


def _so_moi_cap(uid, text, nguong=0.8, min_tu=8):
    """Dinh nghia goc: so moi cap, khong loc gi."""
    tap = {i: bo_shingle(t) for i, t in enumerate(text) if len(_TU.findall(t.lower())) >= min_tu}
    co = {u: False for u in uid}
    for i, j in itertools.combinations(tap, 2):
        if uid[i] != uid[j]:
            s, t = tap[i], tap[j]
            if len(s & t) / len(s | t) >= nguong:
                co[uid[i]] = co[uid[j]] = True
    return co


@pytest.mark.parametrize("seed", range(12))
def test_giong_het_so_moi_cap(seed):
    rng = np.random.default_rng(seed)
    tu = [f"t{i}" for i in range(6 + seed)]           # tu vung nho -> nhieu cum pho bien, nhieu cap gan nguong
    goc = [" ".join(rng.choice(tu, rng.integers(6, 40))) for _ in range(120)]
    text = list(goc)
    for _ in range(60):                               # them ban chep co sua vai tu de quanh nguong 0,8
        w = str(rng.choice(goc)).split()
        for _ in range(int(rng.integers(0, 4))):
            w[int(rng.integers(0, len(w)))] = str(rng.choice(tu))
        text.append(" ".join(w))
    uid = [f"u{rng.integers(0, 90)}" for _ in text]
    assert chep_noi_dung(uid, text).to_dict() == _so_moi_cap(uid, text)


def test_review_toan_cum_pho_bien_van_duoc_so():
    # cum pho bien tren 200 review: ban truoc v11 bo qua khi tim ung vien
    pho_bien = "san pham rat tot giao hang nhanh dong goi can than"
    nen = [f"{pho_bien} so {i}" for i in range(400)]
    uid = [f"n{i}" for i in range(400)]
    r = chep_noi_dung(uid, nen)
    assert r.all()                                    # moi cap chi khac 1 tu cuoi -> Jaccard >= 0,8


def test_rong_va_cung_mot_nguoi():
    assert not chep_noi_dung(["a", "b"], ["ngan", "qua ngan"]).any()
    t = "mot hai ba bon nam sau bay tam chin muoi"
    assert not chep_noi_dung(["a", "a"], [t, t]).any()


def test_v12_shop_khong_tinh_spam_khi_quyet_dinh():
    import chay_ket_hop as ck
    from ket_hop_3_tang import quyet_dinh
    assert ck.SHOP_LA_SPAM is False
    # xs = [khong_spam, review_gia, chi_noi_shop, khong_lien_quan]; chi noi shop -> p quyet dinh thap -> khong 'review_xau'
    xs = np.array([[0.05, 0.02, 0.90, 0.03], [0.05, 0.85, 0.05, 0.05]])
    p = xs[:, 1] + xs[:, 3]
    assert quyet_dinh(p[0], "binh_thuong")["muc"] == "binh_thuong"
    assert quyet_dinh(p[1], "binh_thuong")["muc"] == "review_xau"
