"""Figures of the paper: performance profiles (runs stopped at the limit are NOT counted as solved) and violin plots without tests.
usage: python3 make_figures.py new OUTDIR ../results/benchmark.jsonl"""
from common import *
import json,re,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"cm","font.size":12})
OUT=sys.argv[2]; RES=sys.argv[3] if len(sys.argv)>3 else os.path.join(ROOT,"results","benchmark.jsonl")
d=pd.DataFrame([json.loads(l) for l in open(RES)]); assert len(d)==168; d=d[d.S_status!="infeasible"]
d=pd.DataFrame(dict(borough=d.borough,tc=np.where(d.C_status=="optimal",d.C_time,np.inf),tb=np.where(d.B_status=="optimal",d.B_time,np.inf)))
for nm,x in [("all",d)]+[(b.lower(),d[d.borough==b]) for b in BOROUGHS]:
    for z,T in (("",3600),("zoom_",10)):
        plt.figure(figsize=(6,4.4))
        for c,l,k in (("tc","Compact","tab:blue"),("tb","Decomposition","tab:orange")):
            v=np.sort(x[c][x[c]<=T]); plt.step(np.r_[0,v,T],100*np.r_[0,np.arange(1,len(v)+1),len(v)]/len(x),where="post",label=l,color=k)
        plt.xlabel("Computing time (seconds)"); plt.ylabel("Instances solved (%)"); plt.xlim(0,T); plt.ylim(0,100 if T>10 else None); plt.legend(loc="lower right" if T>10 else "center right"); plt.tight_layout(); plt.savefig(f"{OUT}/perf_{z}{nm}.pdf"); plt.close()
y=pd.read_csv(os.path.join(ROOT,"results","case_study_year.csv")); P=lambda s:np.array([float(v) for v in re.findall(r"\d+\.?\d*(?:e-?\d+)?",s)])
y["pen"]=[-np.log(P(x)).sum() for x in y.x]; h=y[y.design=="hist"].groupby("borough").pen.first(); o=y[y.design=="opt"].copy(); o["pd"]=100*(o.pen/o.borough.map(h)-1); print(o.groupby("borough").pd.mean().round(1).to_dict(),o.groupby("profile").pd.mean().round(1).to_dict())
A=[[],[]];C=[[],[]]
for b in BOROUGHS:
    t=build(b,"2025-01-01","2026-01-01").data.t; s=np.sort(t); qs=np.quantile(t,np.linspace(0,1,2001))
    for _,r in y[(y.borough==b)&y.design.isin(["hist","opt"])].iterrows():
        j=int(r.design=="opt"); be=PROFILES[r.profile][0]; k=math.ceil((1-be)*len(t)-1e-9); A[j].append((t+r.soj,len(t))); C[j].append(s[-k:].mean()+r.soj)
A=[np.concatenate([v for v,_ in a]) for a in A]; print("medians",[np.median(a).round(1) for a in A],"cvar medians",[np.median(c).round(1) for c in C],"cvar red",np.percentile(np.array(C[0])-np.array(C[1]),[0,50,100]).round(1))
for nm,V,yl in (("response_time",[np.quantile(a,np.linspace(0,1,4001)) for a in A],"Expected total response time (min)"),("cvar",C,"CVaR of expected total response time (min)")):
    plt.figure(figsize=(6,4.4)); p=plt.violinplot(V,widths=.8,showmedians=True,showextrema=False)
    for b_,c in zip(p["bodies"],("#cf7c6b","#95c9de")): b_.set_facecolor(c); b_.set_edgecolor("#555"); b_.set_alpha(1)
    p["cmedians"].set_color("k"); plt.xticks([1,2],["Historical benchmark","Optimized design"]); plt.ylabel(yl); plt.ylim(0,None); plt.tight_layout(); plt.savefig(f"{OUT}/violin_{nm}.pdf"); plt.close()
