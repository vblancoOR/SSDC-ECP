"""Held-out test with and without the CVaR constraint, last test of the case study, where each regime has several ambulances.  Two bounds on the probability of waiting:
C_r<=1 (columns one_*) and the sharper C_r<=Lambda_r/mu_r (columns rho_*), which is the one reported in the paper.  Response time until arrival, ZIP codes as demand points (INJURY, SICK), target of 120 minutes.
Designs with the calls of 2024, replay of the recorded calls of January-August 2025.  c_r = mean busy time, so c'mu is the number of ambulances, and kappa=0.1.
Gamma = psi x average of the largest mean response times of the ZIP codes in 2024.  The CVaR observed in 2025 is compared with Gamma also for the designs without the CVaR constraint.  Output: results/held_out_test_bounds.csv"""
# --- data and helpers (calibration of busy and travel times, Erlang C, trace replay) ---
from common import *
import heapq
from math import ceil
d=pd.read_csv(CSV,low_memory=False); d["dt"]=pd.to_datetime(d.INCIDENT_DATETIME,errors="coerce"); d=d[d.INITIAL_CALL_TYPE.isin(TYPES)&d.BOROUGH.isin(BOROUGHS)].copy()
num=lambda s:pd.to_numeric(s.astype(str).str.replace(",",""),errors="coerce")/60
d["tr"]=num(d.INCIDENT_TRAVEL_TM_SECONDS_QY); d["w"]=num(d.DISPATCH_RESPONSE_SECONDS_QY)
def ts(s):
    a=pd.to_datetime(s,format="%m/%d/%Y %I:%M:%S %p",errors="coerce"); m=a.isna(); a[m]=pd.to_datetime(s[m],errors="coerce"); return a
d["busy"]=(ts(d.INCIDENT_CLOSE_DATETIME)-ts(d.FIRST_ASSIGNMENT_DATETIME)).dt.total_seconds()/60
n0=len(d); d=d[(d.tr>0)&(d.busy>0)&(d.w>=0)]; d=d[(d.busy<=d.busy.quantile(.995))&(d.tr<=d.tr.quantile(.995))]; print("kept",len(d),"of",n0,d.dt.min(),d.dt.max())
def C_(a,m):
    if m<=a: return 1.
    B=1.
    for k in range(1,m+1): B=a*B/(k+a*B)
    return B/(1-(a/m)*(1-B))
def replay(t,typ,busy,ms):             # trace-driven FCFS waits with m_r dedicated ambulances
    W=np.zeros(len(t))
    for r,m in enumerate(ms):
        ix=np.flatnonzero(typ==r); h=[0.]*m
        for i in ix: x=max(t[i],h[0]); W[i]=x-t[i]; heapq.heapreplace(h,x+busy[i])
    return W
# ---
import mosek.fusion as mf
CH=["INJURY","SICK"]
def design(p,c,Lam,t,D,al,k,K,Gam,kap=.1,sharp=False):
    n,R=p.shape
    with mf.Model() as M:
        x=M.variable(R,mf.Domain.greaterThan(1e-6)); s=M.variable(n,mf.Domain.binary()); z=M.variable([n,R],mf.Domain.greaterThan(0.)); nu=M.variable(R,mf.Domain.unbounded()); l=M.variable(R,mf.Domain.unbounded()); tau=M.variable(R,mf.Domain.greaterThan(0.)); eta=M.variable(1,mf.Domain.unbounded()); U=M.variable(n,mf.Domain.greaterThan(0.))
        u=mf.Expr.mulElm(mf.Matrix.dense(-np.outer(D,np.ones(R))),mf.Var.repeat(x.reshape([1,R]),n)); Sx=mf.Var.repeat(s.reshape([n,1]),R,1)
        M.constraint(mf.Expr.sub(mf.Expr.sum(mf.Expr.mulElm(mf.Matrix.dense(p),z),1),mf.Expr.mul(al-1,s)),mf.Domain.lessThan(1.)); M.constraint(mf.Expr.sum(s),mf.Domain.greaterThan(k))
        one=mf.Expr.constTerm(R,1.)
        if sharp:
            w=M.variable(R,mf.Domain.unbounded()); M.constraint(mf.Expr.hstack(mf.Expr.add(x,Lam),one,w),mf.Domain.inPExpCone()); lr=mf.Expr.sub(np.log(Lam),w)
        M.constraint(mf.Expr.hstack(mf.Expr.flatten(z),mf.Expr.flatten(Sx),mf.Expr.flatten(mf.Expr.add(u,mf.Expr.repeat(mf.Expr.reshape(lr,1,R),n,0)) if sharp else u)),mf.Domain.inPExpCone()); M.constraint(mf.Expr.hstack(x,one,nu),mf.Domain.inPExpCone()); M.constraint(mf.Expr.hstack(tau,one,l),mf.Domain.inPExpCone()); M.constraint(mf.Expr.sub(mf.Expr.add(nu,l),lr) if sharp else mf.Expr.add(nu,l),mf.Domain.greaterThan(0.))
        M.constraint(mf.Expr.sub(mf.Expr.add(U,mf.Var.repeat(eta,n)),mf.Expr.mul(mf.Matrix.dense(p),tau)),mf.Domain.greaterThan(t)); M.constraint(mf.Expr.add(eta,mf.Expr.mul(1./K,mf.Expr.sum(U))),mf.Domain.lessThan(Gam))
        M.objective(mf.ObjectiveSense.Minimize,mf.Expr.sub(mf.Expr.dot(c,x),mf.Expr.mul(kap,mf.Expr.sum(nu)))); M.setSolverParam("mioTolRelGap",1e-5); M.setSolverParam("mioMaxTime",300.); M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible); M.solve()
        return np.array(x.level()),M.getSolverDoubleInfo("mioObjRelGap")
rows=[]
for b in BOROUGHS:
    q=d[(d.BOROUGH==b)&d.INITIAL_CALL_TYPE.isin(CH)&d.ZIPCODE.notna()].sort_values("dt"); c=q[q.dt<"2025-01-01"]; vc=c.ZIPCODE.value_counts(); Z=sorted(vc[vc>=500].index); n=len(Z)
    q=q[q.ZIPCODE.isin(Z)]; c=q[q.dt<"2025-01-01"]; te=q[q.dt>="2025-01-01"]; T=c.dt.dt.normalize().nunique()*1440
    ct=c.groupby(["ZIPCODE","INITIAL_CALL_TYPE"]).size().unstack(fill_value=0).reindex(index=Z,columns=CH).to_numpy(float); p=ct/ct.sum(1)[:,None]; S=c.groupby("INITIAL_CALL_TYPE").busy.mean().reindex(CH).to_numpy(); t=c.groupby("ZIPCODE").tr.median().reindex(Z).to_numpy(); ob=(c.w+c.tr).groupby(c.ZIPCODE).mean().reindex(Z).to_numpy()
    tt=((te.dt-te.dt.iloc[0]).dt.total_seconds()/60).to_numpy(); ty=te.INITIAL_CALL_TYPE.map({a:i for i,a in enumerate(CH)}).to_numpy(); bu=te.busy.to_numpy(); tv=te.tr.to_numpy(); zi=te.ZIPCODE.map({z:i for i,z in enumerate(Z)}).to_numpy(); nz=np.bincount(zi,minlength=n)
    Lam=ct.sum(0)/T; a=Lam*S; D=120-t
    for tl in (0,1):
        for pr,(beta,al,psi) in PROFILES.items():
            k=ceil(beta*n-1e-9); K=max(1,ceil((1-beta)*n-1e-9)); G0=psi*np.sort(ob)[-K:].mean(); G=G0 if tl else 1e4
            r=dict(borough=b,cvar=tl,profile=pr,alpha=al,beta=beta,Gamma=G0,n_zip=n,required=k/n)
            tm=lambda y:np.sort(t+p@y)[-K:].mean()
            def exok(ms):
                if any(mm<=aa for mm,aa in zip(ms,a)): return False
                C=np.array([C_(aa,int(mm)) for aa,mm in zip(a,ms)]); y=np.array(ms)/S-Lam
                return ((p*C*np.exp(-np.outer(D,y))).sum(1)<=al).sum()>=k and tm(C/y)<=G
            for nm,sh in (("one",False),("rho",True)):
                x,gap=design(p,S,Lam,t,D,al,k,K,G,sharp=sh); m=np.ceil(a+x*S-1e-6).astype(int); rho=a/(a+x*S) if sh else np.ones(2)
                assert ((p*rho*np.exp(-np.outer(D,x))).sum(1)<=al*(1+1e-4)).sum()>=k and tm(rho/x)<=G*(1+1e-4)
                assert exok(m)
                W=replay(tt,ty,bu,m); cv=np.sort(np.bincount(zi,weights=W+tv,minlength=n)/nz)[-K:].mean(); v=np.bincount(zi,weights=(W+tv>120),minlength=n)/nz; r.update({nm+"_fleet":(a+x*S).sum(),nm+"_ambulances":m.sum(),nm+"_sla_ok":(v<=al).mean()>=k/n-1e-9,nm+"_max_violation":v.max(),nm+"_mean_wait":W.mean(),nm+"_gap":gap,nm+"_cvar_obs":cv,nm+"_cvar_ok":cv<=G0})
            lo=[int(v)+1 for v in a]; ex=next(tot for tot in range(sum(lo),60) if any(exok((i,tot-i)) for i in range(lo[0],tot-lo[1]+1))); r["exact_ambulances"]=ex
            rows.append(r)
o=pd.DataFrame(rows)
o.to_csv(os.path.join(ROOT,"results","held_out_test_bounds.csv"),index=False)
for tl,g in o.groupby("cvar"):
    print("with" if tl else "without","CVaR: ambulances (C<=1, C<=rho, exact)",g.one_ambulances.mean().round(1),g.rho_ambulances.mean().round(1),g.exact_ambulances.mean().round(1),
          "| SLAs satisfied",int(g.one_sla_ok.sum()),int(g.rho_sla_ok.sum()),"of",len(g),"| CVaR satisfied",int(g.one_cvar_ok.sum()),int(g.rho_cvar_ok.sum()))
