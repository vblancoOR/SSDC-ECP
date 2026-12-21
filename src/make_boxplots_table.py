"""Boxplots, deviation plots and per-instance LaTeX table of the paper.  usage: python3 make_boxplots_table.py ../results/benchmark.jsonl OUTDIR"""
import json,sys,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"cm","font.size":12})
src,OUT=sys.argv[1:3]
d=pd.DataFrame([json.loads(l) for l in open(src)]).drop_duplicates(["borough","window","profile"],keep="last"); assert len(d)==168
short=d[((d.C_status=="limit")&(d.C_time<.99*3600))]; print("cut short by sleep:",len(short))
PR=["BAL","HARD","COV","REL","TAIL+","TIGHT+"]; W=["wkday_night","wkday_peak","D1_full","D2_full","D3_full","3Days","Week"]; WN=["night","peak","D1","D2","D3","3days","week"]; BO=["BRONX","BROOKLYN","MANHATTAN","QUEENS"]
d["cok"]=(d.C_status=="optimal")&(d.C_time<=3600); d["tc"]=np.where(d.cok,d.C_time,3600.); d["gap"]=100*(d.C_ub-d.C_lb)/d.C_ub; d["dev"]=100*(d.C_ub-d.B_ub)/d.C_ub
f=d[d.S_status!="infeasible"]
def two(x,col,keys,labs,name,size):
    plt.figure(figsize=size); h=[]
    for j,(c,k) in enumerate((("tc","#d3d3d3"),("B_time","white"))):
        p=plt.boxplot([x[x[col]==v][c] for v in keys],positions=np.arange(len(keys))+(-.19 if j==0 else .19),widths=.32,patch_artist=True,flierprops=dict(marker="o",ms=3,mfc="none",mec="#777"),medianprops=dict(color="tab:orange"))
        for b in p["boxes"]: b.set_facecolor(k)
        h.append(p["boxes"][0])
    plt.yscale("log"); plt.xticks(range(len(keys)),labs); plt.ylabel("Computing time (seconds, log scale)"); plt.legend(h,["Compact","Decomposition"],loc="upper left",fontsize=10); lo,hi=plt.ylim(); plt.ylim(lo,hi*6)
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}.pdf"); plt.close()
two(f,"profile",PR,PR,"boxplot_time_by_profile_all",(6.4,4.4))
for b in BO: two(f[f.borough==b],"profile",PR,PR,f"boxplot_time_by_profile_{b.lower()}",(8,4))
sz=[round(d[d.window==w].drop_duplicates("borough").n.mean()) for w in W]
two(f,"window",W,[f"{a}\n({n})" for a,n in zip(WN,sz)],"scalability_boxplot_all",(6.4,4.4))
for col,keys,labs,nm in (("borough",BO,[b.title() for b in BO],"borough"),("profile",PR,PR,"profile"),("window",W,WN,"scenario")):
    plt.figure(figsize=(5,4)); plt.axhline(0,color="#bbb",lw=.8)
    p=plt.boxplot([f[f[col]==v].dev for v in keys],patch_artist=True,widths=.6,flierprops=dict(marker="o",ms=3.5,mfc="none",mec="#555"),medianprops=dict(color="k"))
    for b in p["boxes"]: b.set_facecolor("#e3e3e3")
    plt.xticks(range(1,len(keys)+1),labs); plt.ylabel("Deviation (%)"); plt.tight_layout(); plt.savefig(f"{OUT}/dev_by_{nm}.pdf"); plt.close()
# table: only instances are listed, one longtable
t=lambda v:f"{v:.1f}" if v>=.1 else "$<0.1$"
R=[]
for b in BO:
    for w,wn in zip(W,WN):
        for p in PR:
            r=d[(d.borough==b)&(d.window==w)&(d.profile==p)].iloc[0]; head=f"{b.title()} & \\textsc{{{wn}}} & {p} & {r.n} & {r.edges}"
            if r.S_status=="infeasible": R.append(head+r" & \multicolumn{8}{c}{infeasible} \\"); continue
            R.append(head+f" & {r.C_ub:.3f} & {r.C_lb:.3f} & {r.gap:.1f} & {'TL' if not r.cok else t(r.C_time)} & {r.B_ub:.3f} & {r.B_lb:.3f} & {t(r.B_time)} & {int(r.B_it)} \\\\".replace("& -0.0 &","& 0.0 &"))
        R.append(r"\addlinespace[2pt]")
    if b!="QUEENS": R.append(r"\midrule")
open(f"{OUT}/table_instances.tex","w").write("\n".join(R)+"\n")
u=f[~f.cok]; g=lambda s:s.round(1).to_dict()
print("compact unsolved",len(u),"of",len(f),round(100*len(u)/len(f),1),"% by window",u.window.value_counts().to_dict(),"by borough",u.borough.value_counts().to_dict(),"gap",g(u.groupby("borough").gap.mean()),"range",u.gap.min().round(1),u.gap.max().round(1))
print("decomposition max",f.B_time.max(),"median",f.B_time.median(),"compact median",f.C_time.median(),"faster in",(f.B_time<f.C_time).sum(),"cuts med/max",f.B_it.median(),f.B_it.max())
print("3days max B/C",g(f[f.window=="3Days"][["B_time","tc"]].max()),"week median B/C",g(f[f.window=="Week"][["B_time","tc"]].median()))
print("dev unsolved range",u.dev.min(),u.dev.max(),"dev solved range",f[f.cok].dev.min(),f[f.cok].dev.max()); print("dev week by profile",g(f[f.window=="Week"].groupby("profile").dev.max()))
print("agreement",((f.B_ub-f.exact)/f.exact).max(),((f.B_lb-f.exact)/f.exact).max(),"C",((f.C_lb-f.exact)/f.exact).max()); print("master share",(f.B_tM/f.B_time).median())
