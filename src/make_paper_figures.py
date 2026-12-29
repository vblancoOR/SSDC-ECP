"""Figures 2 to 4 of the paper and figures of the supplement, with text sized for the page.
usage: python3 make_paper_figures.py OUTDIR"""
from common import *
import json,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT=sys.argv[1]
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times"],"mathtext.fontset":"cm","font.size":12,"pdf.fonttype":42})
# Performance profiles (Figure 2 of the paper and supplement)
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
# Cost by coverage and by profile (Figure 4 of the paper)
plt.rcParams["font.size"]=11.5
BO=["BRONX","BROOKLYN","MANHATTAN","QUEENS"]; COL=dict(zip(BO,("#2a78d6","#eb6834","#1baa7a","#7a5bd0"))); LS=dict(zip(BO,("-","--","-.",":")))
def clean(ax,s=("top","right")): [ax.spines[k].set_visible(False) for k in s]
c=pd.read_csv(ROOT+"/results/coverage_cost.csv"); c=c[(c.kappa==.1)&(c.beta<=.95)]
fig,ax=plt.subplots(figsize=(4.2,3.2))
for b in BO: g=c[c.borough==b].sort_values("beta"); ax.plot(100*g.beta,g.cost,color=COL[b],ls=LS[b],lw=2,label=b.title())
ax.set(xlabel=r"Minimum coverage $\beta$ (%)",ylabel="Cost increase (%)",xlim=(50,95),ylim=(0,800)); ax.set_xticks([50,60,70,80,90,95]); ax.legend(loc="upper left",fontsize=10.5); clean(ax); fig.tight_layout(); fig.savefig(OUT+"/cost_coverage.pdf"); plt.close()
y=pd.read_csv(ROOT+"/results/case_study_year.csv"); g=y[y.design=="opt"].pivot(index="profile",columns="borough",values="cost"); PS=["REL","TAIL+","COV","TIGHT+","HARD","BAL"]
fig,ax=plt.subplots(figsize=(4.2,3.2))
for j,b in enumerate(BO): ax.bar(np.arange(6)+(j-1.5)*.2,g.loc[PS,b],width=.17,color=COL[b],label=b.title())
ax.set_xticks(range(6),[f"{p}\n{100*PROFILES[p][0]:.0f}%" for p in PS],fontsize=10); ax.set(ylabel="Cost increase (%)",xlabel=r"Profile and its coverage $\beta$",ylim=(0,800)); ax.legend(loc="upper left",fontsize=10.5); clean(ax); fig.tight_layout(); fig.savefig(OUT+"/cost_profile.pdf"); plt.close()
# Computing times (Figure 3 of the paper and supplement) and deviations, response times and CVaR (supplement)
plt.rcParams["font.size"]=11
d=pd.DataFrame([json.loads(l) for l in open(ROOT+"/results/benchmark.jsonl")]).drop_duplicates(["borough","window","profile"],keep="last"); assert len(d)==168
PRO=["BAL","HARD","COV","REL","TAIL+","TIGHT+"]; W=["wkday_night","wkday_peak","D1_full","D2_full","D3_full","3Days","Week"]; WN=["night","peak","D1","D2","D3","3days","week"]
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
y=pd.read_csv(ROOT+"/results/case_study_year.csv"); A=[[],[]];C=[[],[]]; RT={}; cv=[]
for b in BOROUGHS:
    t=build(b,"2025-01-01","2026-01-01").data.t; s=np.sort(t)
    for _,r in y[(y.borough==b)&y.design.isin(["hist","opt"])].iterrows():
        j=int(r.design=="opt"); k=math.ceil((1-PROFILES[r.profile][0])*len(t)-1e-9); A[j].append(t+r.soj); C[j].append(s[-k:].mean()+r.soj); RT[b,r.profile,j]=A[j][-1]; cv.append((b,r.profile,j,C[j][-1]))
A=[np.concatenate(a) for a in A]
for nm,V,yl in (("response_time",[np.quantile(a,np.linspace(0,1,4001)) for a in A],"Expected response time (min)"),("cvar",C,"CVaR (min)")):
    fig,ax=plt.subplots(figsize=(4.2,3.1)); p=ax.violinplot(V,widths=.8,showmedians=True,showextrema=False)
    for b_,c in zip(p["bodies"],("#cf7c6b","#95c9de")): b_.set_facecolor(c); b_.set_edgecolor("#555"); b_.set_alpha(1)
    p["cmedians"].set_color("k"); ax.set_xticks([1,2],["Historical benchmark","Optimized design"]); ax.set_ylabel(yl); ax.set_ylim(0,95); fig.tight_layout(); fig.savefig(f"{OUT}/violin_{nm}.pdf"); plt.close()
# Response times, CVaR and utilization by borough and by profile (supplement)
cv=pd.DataFrame(cv,columns=["borough","profile","j","cvar"]).pivot(index=["borough","profile"],columns="j",values="cvar"); m=(100*(cv[1]/cv[0]-1)).rename("cvar").reset_index().merge(y[y.design=="opt"][["borough","profile","cong"]])
for col,keys,labs in (("borough",BO,[b.title() for b in BO]),("profile",PS,PS)):
    fig,ax=plt.subplots(figsize=(4.2,3.1)); h=[]
    for j,cl in enumerate(("#cf7c6b","#95c9de")):
        V=[np.concatenate([v for (b,p,i),v in RT.items() if i==j and (b if col=="borough" else p)==k]) for k in keys]
        p=ax.boxplot(V,positions=np.arange(len(keys))+(-.19 if j==0 else .19),widths=.32,patch_artist=True,showfliers=False,medianprops=dict(color="k"))
        for b in p["boxes"]: b.set_facecolor(cl)
        h.append(p["boxes"][0])
    ax.set_xticks(range(len(keys)),labs,fontsize=10); ax.set_ylabel("Expected response time (min)"); ax.set_ylim(0,112); ax.legend(h,["Historical","Optimized"],loc="upper center",ncol=2,frameon=False,fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/response_time_by_{col}.pdf"); plt.close()
    for v,yl in (("cvar","CVaR change (%)"),("cong","Utilization change (%)")):
        g=m.groupby(col)[v].mean().loc[keys]; fig,ax=plt.subplots(figsize=(4.2,3.1)); b=ax.bar(labs,g,color="#95c9de",width=.7); ax.bar_label(b,fmt="%.0f",padding=3); ax.set(ylabel=yl,ylim=(-100,0)); ax.tick_params(axis="x",length=0,labelsize=10); ax.xaxis.tick_top(); clean(ax,("bottom","right")); fig.tight_layout(); fig.savefig(f"{OUT}/{'cvar' if v=='cvar' else 'utilization'}_by_{col}.pdf"); plt.close()
