"""Figures 2 to 6 of the paper, and performance profiles and computing times by borough of the supplement, with text sized for the page.
usage: python3 make_paper_figures.py OUTDIR"""
from common import *
import json,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT=sys.argv[1]
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"cm","font.size":12,"pdf.fonttype":42})
# Figures 2 (performance profiles) and 6 (congestion and cost by borough)
d=pd.DataFrame([json.loads(l) for l in open(ROOT+"/results/benchmark.jsonl")]); d=d[d.S_status!="infeasible"]; assert len(d)==167
T=lambda x,m:np.where(x[m+"_status"]=="optimal",x[m+"_time"],np.inf)
for nm,x in [("all",d)]+[(b.lower(),d[d.borough==b]) for b in BOROUGHS]:
    for z,X in (("",3600),("zoom_",10)):
        fig,ax=plt.subplots(figsize=(4.2,3.1))
        for v,l,k,s in ((T(x,"C"),"Compact","tab:blue","--"),(T(x,"B"),"Decomposition","tab:orange","-")):
            w=np.sort(v[v<=X]); ax.step(np.r_[0,w,X],100*np.r_[0,np.arange(1,len(w)+1),len(w)]/len(x),where="post",label=l,color=k,ls=s,lw=2)
        ax.set(xlabel="Computing time (seconds)",ylabel="Instances solved (%)",xlim=(0,X),ylim=(0,106)); ax.set_yticks(range(0,101,20))
        if X>10: ax.set_xticks([0,1200,2400,3600])
        ax.legend(loc="lower right" if X>10 else "center right"); fig.tight_layout(); fig.savefig(f"{OUT}/perf_{z}{nm}.pdf"); plt.close()
y=pd.read_csv(ROOT+"/results/case_study_year.csv"); P=lambda s:np.array(s.strip("[]").split(),float)
y["pen"]=[-np.log(P(x)).sum() for x in y.x]; h=y[y.design=="hist"].groupby("borough").pen.first(); o=y[y.design=="opt"].copy(); o["pd"]=100*(o.pen/o.borough.map(h)-1)
g=o.groupby("borough")[["pd","cost"]].mean()
for c,nm,yl,lim in (("pd","cong","Congestion change (%)",(-68,0)),("cost","cost","Cost increase (%)",(0,345))):
    fig,ax=plt.subplots(figsize=(4.2,3.1)); b=ax.bar([s.title() for s in g.index],g[c],color="#95c9de",width=.7)
    ax.bar_label(b,fmt="%.0f",padding=3); ax.set(ylabel=yl,ylim=lim)
    if c=="pd": ax.xaxis.tick_top(); ax.tick_params(axis="x",length=0)
    for s in ("right","bottom" if c=="pd" else "top"): ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/barplot_{nm}_borough.png",dpi=300); plt.close()
# Figures 3 (computing times), 4 (deviations) and 5 (response times and CVaR)
plt.rcParams["font.size"]=11
d=pd.DataFrame([json.loads(l) for l in open(ROOT+"/results/benchmark.jsonl")]).drop_duplicates(["borough","window","profile"],keep="last"); assert len(d)==168
PRO=["BAL","HARD","COV","REL","TAIL+","TIGHT+"]; W=["wkday_night","wkday_peak","D1_full","D2_full","D3_full","3Days","Week"]; WN=["night","peak","D1","D2","D3","3days","week"]; BO=["BRONX","BROOKLYN","MANHATTAN","QUEENS"]
d["cok"]=(d.C_status=="optimal")&(d.C_time<=3600); d["tc"]=np.where(d.cok,d.C_time,3600.); d["dev"]=100*(d.C_ub-d.B_ub)/d.C_ub; f=d[d.S_status!="infeasible"]
def two(f,col,keys,labs,name,size=(4.3,3.3)):
    fig,ax=plt.subplots(figsize=size); h=[]
    for j,(c,k) in enumerate((("tc","#d3d3d3"),("B_time","white"))):
        p=ax.boxplot([f[f[col]==v][c] for v in keys],positions=np.arange(len(keys))+(-.19 if j==0 else .19),widths=.32,patch_artist=True,flierprops=dict(marker="o",ms=3,mfc="none",mec="#777"),medianprops=dict(color="tab:orange",lw=1.6))
        for b in p["boxes"]: b.set_facecolor(k)
        h.append(p["boxes"][0])
    ax.set_yscale("log"); ax.set_xticks(range(len(keys)),labs,fontsize=10); ax.set_ylabel("Computing time (seconds)"); ax.set_ylim(.008,1.2e5)
    ax.legend(h,["Compact","Decomposition"],loc="upper center",ncol=2,fontsize=10,frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/{name}.pdf"); plt.close()
two(f,"profile",PRO,PRO,"boxplot_time_by_profile_all")
for b in BO: two(f[f.borough==b],"profile",PRO,PRO,f"boxplot_time_by_profile_{b.lower()}",(5.2,3.1))
sz=[round(d[d.window==w].drop_duplicates("borough").n.mean()) for w in W]; two(f,"window",W,[f"{a}\n({n})" for a,n in zip(WN,sz)],"scalability_boxplot_all")
for col,keys,labs,nm in (("borough",BO,[b.title() for b in BO],"borough"),("profile",PRO,PRO,"profile"),("window",W,WN,"scenario")):
    fig,ax=plt.subplots(figsize=(2.95,2.9)); ax.axhline(0,color="#bbb",lw=.8)
    p=ax.boxplot([f[f[col]==v].dev for v in keys],patch_artist=True,widths=.6,flierprops=dict(marker="o",ms=3.5,mfc="none",mec="#555"),medianprops=dict(color="k"))
    for b in p["boxes"]: b.set_facecolor("#e3e3e3")
    ax.set_xticks(range(1,len(keys)+1),labs,rotation=45,ha="right",rotation_mode="anchor"); ax.set_ylabel("Deviation (%)"); ax.set_ylim(-5,92)
    fig.subplots_adjust(left=.2,right=.97,top=.97,bottom=.27); fig.savefig(f"{OUT}/dev_by_{nm}.pdf"); plt.close()
y=pd.read_csv(ROOT+"/results/case_study_year.csv"); A=[[],[]];C=[[],[]]
for b in BOROUGHS:
    t=build(b,"2025-01-01","2026-01-01").data.t; s=np.sort(t)
    for _,r in y[(y.borough==b)&y.design.isin(["hist","opt"])].iterrows():
        j=int(r.design=="opt"); k=math.ceil((1-PROFILES[r.profile][0])*len(t)-1e-9); A[j].append(t+r.soj); C[j].append(s[-k:].mean()+r.soj)
A=[np.concatenate(a) for a in A]
for nm,V,yl in (("response_time",[np.quantile(a,np.linspace(0,1,4001)) for a in A],"Expected response time (min)"),("cvar",C,"CVaR (min)")):
    fig,ax=plt.subplots(figsize=(4.2,3.1)); p=ax.violinplot(V,widths=.8,showmedians=True,showextrema=False)
    for b_,c in zip(p["bodies"],("#cf7c6b","#95c9de")): b_.set_facecolor(c); b_.set_edgecolor("#555"); b_.set_alpha(1)
    p["cmedians"].set_color("k"); ax.set_xticks([1,2],["Historical benchmark","Optimized design"]); ax.set_ylabel(yl); ax.set_ylim(0,95); fig.tight_layout(); fig.savefig(f"{OUT}/violin_{nm}.pdf"); plt.close()
