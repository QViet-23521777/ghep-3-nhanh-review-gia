"""Kiem tra them sau h4/h5 (khong co trong ke hoach): dac trung nao tao diem, cap gia-that trong cung SP, trung nguoi viet. Chi doc."""
import sys
src=open(r"D:\hanh_vi_v2\ghep_hoc\h4_so_model_ghep.py",encoding="utf-8").read().split("# bootstrap cap")[0]
__file__=r"D:\hanh_vi_v2\ghep_hoc\h4_so_model_ghep.py"
exec(src)
Y=y.to_numpy()
def auc(s,m): return roc_auc_score(Y[m],np.asarray(s)[m])
T=te.to_numpy()
lr=model("LR",1,Y[tr]).fit(X.loc[tr,TAT_CA],Y[tr])
for ts in LUOI["LR"]:
    m=model("LR",ts,Y[tr]).fit(X.loc[tr,TAT_CA],Y[tr]); print("LR",ts,round(average_precision_score(Y[va],m.predict_proba(X.loc[va,TAT_CA])[:,1]),4))
nm=lr[0].get_feature_names_out(TAT_CA); w=lr[-1].coef_[0]
print("trong so:",[(nm[i],round(w[i],2)) for i in np.argsort(-abs(w))[:14]])
print("AUC don le test (tong):",sorted([(c_,round(auc(X[c_].fillna(X[c_].median()),T),3)) for c_ in TAT_CA],key=lambda z:-abs(z[1]-.5))[:14])
def h(cot,ten="LR"):
    s,ts,ap=hoc(ten,cot); return s,ap
def pair(s,mask):
    z=pd.DataFrame({"s":np.asarray(s)[mask],"y":Y[mask],"p":d.product_id[mask].to_numpy()}); per=[]
    for _,q in z.groupby("p"):
        a,b_=q.s[q.y==1].to_numpy(),q.s[q.y==0].to_numpy()
        if len(a) and len(b_):
            D=a[:,None]-b_[None]; per.append(((D>0).sum()+.5*(D==0).sum(),D.size))
    per=np.array(per); r=np.random.default_rng(0); B=[]
    for _ in range(1000):
        i=r.integers(0,len(per),len(per)); B.append(per[i,0].sum()/per[i,1].sum())
    return f"{per[:,0].sum()/per[:,1].sum():.3f} [{np.quantile(B,.025):.3f};{np.quantile(B,.975):.3f}] SP={len(per)} cap={int(per[:,1].sum())}"
sets={"all":TAT_CA,"chi log_so_comment":["log_so_comment"],"chi san_pham":COT["san_pham"],"san_pham bo log_so_comment":[c_ for c_ in COT["san_pham"] if c_!="log_so_comment"],
"all bo log_so_comment":[c_ for c_ in TAT_CA if c_!="log_so_comment"],"all bo log_so_review":[c_ for c_ in TAT_CA if c_!="log_so_review"],"chi hoat_dong":COT["hoat_dong"],"chi comment":COT["comment"]}
for k,cot in sets.items():
    s,ap=h(cot); print(f"{k}: AUC test {auc(s,T):.3f} PR {average_precision_score(Y[T],s[T]):.3f} | cap trong SP {pair(s,T)}")
# nguoi trung
u=d.user_id.to_numpy(); print("nguoi test da co trong train:",round(np.isin(u[T],u[tr.to_numpy()]).mean(),3), "| nguoi co nhan",d.user_id[L].nunique(),"review",int(L.sum()))
s,_=h(TAT_CA); new=T&~np.isin(u,u[tr.to_numpy()]); print("AUC test, nguoi moi:",round(auc(s,new),3),int(new.sum()))
lb=d[L].assign(y=Y[L]); g2=lb.groupby("user_id").y.nunique(); print("nguoi mang ca 2 nhan",int((g2>1).sum()))
print(lb.groupby(["fake_review_product","y"]).size())
print("so_comment theo nhan SP:",d.groupby("product_id").agg(n=("so_comment","first"),f=("fake_review_product","first")).groupby("f").n.describe().round(1).to_string())
mix=lb.groupby("product_id").y.nunique(); print("SP co ca 2 nhan trong mau (moi phan):",lb[lb.product_id.isin(mix[mix>1].index)].groupby("phan").agg(sp=("product_id","nunique"),r=("y","size"),that=("y",lambda v:(v==0).sum())).to_string())
r=pd.read_csv(r"D:\Download\hollenbeck_fake\public_reviews_dataset_cleaned.csv",low_memory=False)
print("cot raw",list(r.columns))
f=r.reviewer_labeled_fake.eq(1);o=r.reviewer_labeled_honest.eq(1)
print("raw nhan:",pd.crosstab(r.fake_review_product,[f,o]).to_string())
q=r.assign(f=f,o=o).groupby("asin")[["f","o"]].sum(); q=q[(q.f>0)&(q.o>0)]; print("raw SP co ca 2 nhan",len(q),q.sum().to_dict())
