"""Kiem tra them (khong co trong ke hoach): cach lay mau anh huong the nao den ti le review ngan theo SP. Chi doc."""
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score as A
G=r"D:\hanh_vi_v2\data"
def bs(y,s):
    y=np.asarray(y);s=np.asarray(s);r=np.random.default_rng(0);v=[]
    for _ in range(500):
        i=r.integers(0,len(y),len(y)); v.append(A(y[i],s[i]))
    return f"{A(y,s):.3f} [{np.quantile(v,.025):.3f};{np.quantile(v,.975):.3f}] n={len(y)}"
c=pd.read_parquet(G+r"\ghep_hoc\sp_comment.parquet",columns=["review_id","product_id","chung_chung","bi_co"])
n=pd.read_csv(G+r"\can_dich\hollenbeck_mau_A_day_du.csv",low_memory=False)
n["lab"]=n.reviewer_labeled_fake.notna()|n.reviewer_labeled_honest.notna()
m=c.merge(n,on="review_id")
f=m.groupby("product_id").fake_review_product.first()
print("ti le co nhan trong mau, theo loai SP:",m.groupby("fake_review_product").lab.mean().round(3).to_dict())
print("chung_chung theo (SP mua gia, co nhan):",m.groupby(["fake_review_product","lab"]).chung_chung.mean().round(3).to_dict())
for ten,q in (("tat ca",m),("chi review KHONG nhan",m[~m.lab])):
    for k in ("chung_chung","bi_co"):
        z=q.groupby("product_id")[k].mean(); print("AUC SP,",ten,k,bs(f[z.index],-z))
r=pd.read_csv(r"D:\Download\hollenbeck_fake\public_reviews_dataset_cleaned.csv",low_memory=False)
r["w"]=r.review_text.fillna("").str.split().str.len(); r["ng"]=r.w<=8
r["lab"]=r.reviewer_labeled_fake.notna()|r.reviewer_labeled_honest.notna()
r["t"]=pd.to_datetime(r.review_date,errors="coerce"); r["s"]=pd.to_datetime(r.fake_review_campaign_start_date,errors="coerce")
fr=r.groupby("asin").fake_review_product.first()
R=r[r.asin.isin(n.asin.unique())]
for ten,q in (("1000 SP mau A, 40 review da lay",R[R.review_id.isin(n.review_id)]),("cung 1000 SP, TOAN BO review",R),("toan bo, bo review co nhan",R[~R.lab]),("cung SP, 40 review NGAU NHIEN",R.sample(frac=1,random_state=1).groupby("asin").head(40)),("tat ca SP >=20",r[r.groupby("asin").w.transform("size")>=20])):
    z=q.groupby("asin").ng.mean(); print("AUC ti le ngan (<=8 tu, tieng Anh)",ten,bs(fr[z.index],-z))
print("review/SP toan bo:",R.groupby(["fake_review_product","asin"]).size().groupby("fake_review_product").median().to_dict())
print("SP mua gia co ngay bat dau:",R[R.fake_review_product].groupby("asin").s.first().notna().sum())
q=r.assign(f=r.reviewer_labeled_fake.eq(1),o=r.reviewer_labeled_honest.eq(1)).groupby("asin").agg(f=("f","sum"),o=("o","sum"),g=("fake_review_product","first"))
x=q[(q.f>0)&(q.o>0)]; print("SP raw co 2 nhan:",x.groupby("g").agg(sp=("f","size"),gia=("f","sum"),that=("o","sum"),).to_string()); print("cap",int((x.f*x.o).sum()),"trong mau A",x.index.isin(n.asin.unique()).sum())
print("fake=0 dem:",r.reviewer_labeled_fake.value_counts(dropna=False).to_dict(),r.reviewer_labeled_honest.value_counts(dropna=False).to_dict())
