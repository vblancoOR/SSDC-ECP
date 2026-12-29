"""Case study with the full 2025 data (no conflicts): cost by coverage level, and the 24 designs of the paper with other values of kappa.
Coverage: alpha=0.05 with kappa=0.1 (figure of the paper), and alpha=0.05 and 0.01 with kappa=0.01, where the SLAs determine the capacities, without the CVaR constraint.
Output: results/coverage_cost.csv and results/kappa_sensitivity.csv.  usage: python3 coverage_cost.py [OUTDIR]"""
from common import *
OUT=sys.argv[1] if len(sys.argv)>1 else os.path.join(ROOT,"results")
rows=[]; sens=[]
for b in BOROUGHS:
    I=build(b,"2025-01-01 00:00:00","2026-01-01 00:00:00").data; D=I.t_ub-I.t; ds=np.sort(D)[::-1]; n=len(D); L=I.Lambda; mh=I.mu_hat; pi=I.pi; one=np.ones(4); ms=np.sort(I.t)
    def solve(be,al,ka,tail=1e6):
        v,x=capacity(pi,L,one,ka,[(pi,ds[math.ceil(be*n-1e-9)-1],al)],tail); return x
    def rep(x): return dict(cost=100*((L+x).sum()/mh.sum()-1),soj=pi@(1/x),util=(L/(L+x)).mean())
    print(b,"hist mean util",(L/mh).mean().round(3),"sojourn",(pi@(1/(mh-L))).round(1))
    for al,ka in ((.05,.1),(.05,.01),(.01,.01)):
        for be in np.round(np.arange(.5,.9801,.02 if ka==.1 else .05),3) if ka==.1 else (.5,.7,.8,.9,.95):
            rows.append(dict(borough=b,alpha=al,kappa=ka,beta=float(be),D=ds[math.ceil(be*n-1e-9)-1],**rep(solve(be,al,ka))))
        if ka==.1:
            rows.append(dict(borough=b,alpha=al,kappa=ka,beta=.95,D=ds[math.ceil(.95*n)-1],**rep(solve(.95,al,ka))))
    for p,(be,al,psi) in PROFILES.items():
        K=math.ceil((1-be)*n-1e-9); G=psi*cvar_gamma(I.t_ub,be); tail=G-ms[-K:].mean(); d=ds[math.ceil(be*n-1e-9)-1]
        for ka in (.02,.05,.1,.2):
            x=solve(be,al,ka,tail); sens.append(dict(borough=b,profile=p,kappa=ka,sla=bool(pi@np.exp(-x*d)>al*(1-1e-4)),tail=bool(pi@(1/x)>tail*(1-1e-4)),**rep(x)))
pd.DataFrame(rows).sort_values(["borough","alpha","kappa","beta"]).to_csv(OUT+"/coverage_cost.csv",index=False)
s=pd.DataFrame(sens); s.to_csv(OUT+"/kappa_sensitivity.csv",index=False); print(s.groupby("kappa").agg(sla=("sla","sum"),cvar=("tail","sum"),cost_min=("cost","min"),cost_max=("cost","max")).round(1))
