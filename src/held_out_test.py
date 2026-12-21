"""Held-out test of the case study (last paragraph of Section 5). Response time until arrival with ZIP codes as demand points (INJURY, SICK). Design on 2024, trace replay on Jan-Aug 2025.
c_r=mean busy time, so c'mu = number of ambulances; kappa=0.1; Gamma = psi x mean of the k largest observed mean response times by ZIP."""
# --- data and helpers (calibration of busy and travel times, Erlang C, trace replay) ---
from common import *
import heapq, itertools
from math import exp,log,ceil,floor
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
def opt(pi,Lam,om,kap,D,al,tail):      # fleet-cost model; capacity() is exact for a single binding margin
    return capacity(pi,Lam,1/om,kap,[(pi,D,al)],tail)[1]
def replay(t,typ,busy,ms):             # trace-driven FCFS waits with m_r dedicated ambulances
    W=np.zeros(len(t))
    for r,m in enumerate(ms):
        ix=np.flatnonzero(typ==r); h=[0.]*m
        for i in ix: x=max(t[i],h[0]); W[i]=x-t[i]; heapq.heapreplace(h,x+busy[i])
    return W
# ---
import mosek.fusion as mf
CH=["INJURY","SICK"]
def design(p,c,Lam,t,D,al,k,K,Gam,kap=.1):
    n,R=p.shape
    with mf.Model() as M:
        x=M.variable(R,mf.Domain.greaterThan(1e-6)); s=M.variable(n,mf.Domain.binary()); z=M.variable([n,R],mf.Domain.greaterThan(0.)); nu=M.variable(R,mf.Domain.unbounded()); l=M.variable(R,mf.Domain.unbounded()); tau=M.variable(R,mf.Domain.greaterThan(0.)); eta=M.variable(1,mf.Domain.unbounded()); U=M.variable(n,mf.Domain.greaterThan(0.))
        u=mf.Expr.mulElm(mf.Matrix.dense(-np.outer(D,np.ones(R))),mf.Var.repeat(x.reshape([1,R]),n)); Sx=mf.Var.repeat(s.reshape([n,1]),R,1)
        M.constraint(mf.Expr.hstack(mf.Expr.flatten(z),mf.Expr.flatten(Sx),mf.Expr.flatten(u)),mf.Domain.inPExpCone())
        M.constraint(mf.Expr.sub(mf.Expr.sum(mf.Expr.mulElm(mf.Matrix.dense(p),z),1),mf.Expr.mul(al-1,s)),mf.Domain.lessThan(1.)); M.constraint(mf.Expr.sum(s),mf.Domain.greaterThan(k))
        one=mf.Expr.constTerm(R,1.); M.constraint(mf.Expr.hstack(x,one,nu),mf.Domain.inPExpCone()); M.constraint(mf.Expr.hstack(tau,one,l),mf.Domain.inPExpCone()); M.constraint(mf.Expr.add(nu,l),mf.Domain.greaterThan(0.))
        M.constraint(mf.Expr.sub(mf.Expr.add(U,mf.Var.repeat(eta,n)),mf.Expr.mul(mf.Matrix.dense(p),tau)),mf.Domain.greaterThan(t)); M.constraint(mf.Expr.add(eta,mf.Expr.mul(1./K,mf.Expr.sum(U))),mf.Domain.lessThan(Gam))
        M.objective(mf.ObjectiveSense.Minimize,mf.Expr.sub(mf.Expr.dot(c,x),mf.Expr.mul(kap,mf.Expr.sum(nu)))); M.setSolverParam("mioTolRelGap",1e-5); M.setSolverParam("mioMaxTime",300.); M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible); M.solve()
        return np.array(x.level()),M.getSolverDoubleInfo("mioObjRelGap")
rows=[]
for b in BOROUGHS:
    q=d[(d.BOROUGH==b)&d.INITIAL_CALL_TYPE.isin(CH)&d.ZIPCODE.notna()].sort_values("dt"); c=q[q.dt<"2025-01-01"]; vc=c.ZIPCODE.value_counts(); Z=sorted(vc[vc>=500].index); n=len(Z)
    q=q[q.ZIPCODE.isin(Z)]; c=q[q.dt<"2025-01-01"]; te=q[q.dt>="2025-01-01"]; T=c.dt.dt.normalize().nunique()*1440
    ct=c.groupby(["ZIPCODE","INITIAL_CALL_TYPE"]).size().unstack(fill_value=0).reindex(index=Z,columns=CH).to_numpy(float); p=ct/ct.sum(1)[:,None]; S=c.groupby("INITIAL_CALL_TYPE").busy.mean().reindex(CH).to_numpy(); t=c.groupby("ZIPCODE").tr.median().reindex(Z).to_numpy(); ob=(c.w+c.tr).groupby(c.ZIPCODE).mean().reindex(Z).to_numpy()
    hr=c.groupby(["INITIAL_CALL_TYPE",c.dt.dt.hour]).size().unstack(fill_value=0).reindex(CH).to_numpy()*24/T
    tt=((te.dt-te.dt.iloc[0]).dt.total_seconds()/60).to_numpy(); ty=te.INITIAL_CALL_TYPE.map({a:i for i,a in enumerate(CH)}).to_numpy(); bu=te.busy.to_numpy(); tv=te.tr.to_numpy(); zi=te.ZIPCODE.map({z:i for i,z in enumerate(Z)}).to_numpy(); nz=np.bincount(zi,minlength=n)
    for rate,tl in (("mean",0),("peak",0),("mean",1),("peak",1)):
        Lam=ct.sum(0)/T if rate=="mean" else hr.max(1); a=Lam*S
        for TT in (120,60):
            D=TT-t
            for pr,(beta,al,psi) in PROFILES.items():
                k=ceil(beta*n-1e-9); K=max(1,ceil((1-beta)*n-1e-9)); G=psi*np.sort(ob)[-K:].mean() if tl else 1e4
                x,gap=design(p,S,Lam,t,D,al,k,K,G)
                tm=lambda y:np.sort(t+p@y)[-K:].mean()                       # y = mean waits
                okx=lambda x:((p*np.exp(-np.outer(D,x))).sum(1)<=al*(1+1e-6)).sum()>=k and tm(1/x)<=G*(1+1e-6)
                F=a+x*S; m=np.ceil(F-1e-6).astype(int)
                def exok(ms):
                    if any(mm<=aa for mm,aa in zip(ms,a)): return False
                    C=np.array([C_(aa,int(mm)) for aa,mm in zip(a,ms)]); y=np.array(ms)/S-Lam
                    return ((p*C*np.exp(-np.outer(D,y))).sum(1)<=al).sum()>=k and tm(C/y)<=G
                lo=[int(v)+1 for v in a]; ex=next(min(cs,key=lambda ms:abs(ms[0]/a[0]-ms[1]/a[1])) for tot in range(sum(lo),m.sum()+1) if (cs:=[(i,tot-i) for i in range(lo[0],tot-lo[1]+1) if exok((i,tot-i))]))
                def cheap(f):
                    l,h=1e-9,1e3
                    for _ in range(60):
                        z=(l+h)/2; l,h=(l,z) if okx(f(z)) else (z,h)
                    return (a+f(h)*S).sum()
                fp=cheap(lambda z:z*a/S); fe=cheap(lambda z:np.full(2,z)); sl=(p*np.exp(-np.outer(D,x))).sum(1)
                r=dict(borough=b,n=n,rate=rate,tail=tl,Gam=G,T=TT,profile=pr,alpha=al,beta=beta,need=k/n,fleet=F.sum(),gap=gap,M=m.sum(),m=tuple(map(int,m)),Mex=sum(ex),ex=tuple(ex),prop=fp/F.sum()-1,eqs=fe/F.sum()-1,bind_sla=bool(np.sort(sl)[k-1]>al*(1-1e-3)),bind_tail=bool(tm(1/x)>G*(1-1e-4)),kap0=bool(np.allclose(x,.1/S,rtol=1e-3)),N=len(te))
                for nm,ms in (("b",m),("e",ex)):
                    W=replay(tt,ty,bu,ms); v=np.bincount(zi,weights=(W+tv>TT),minlength=n)/nz; r[nm+"_cov"]=(v<=al).mean(); r[nm+"_viol"]=(W+tv>TT).mean(); r[nm+"_vmax"]=v.max(); r[nm+"_wait"]=W.mean()
                rows.append(r)
o=pd.DataFrame(rows); o.to_csv(os.path.join(ROOT,"results","held_out_test.csv"),index=False)
pd.set_option("display.width",230,"display.max_columns",40)
for (tl,rt,TT),g in o.groupby(["tail","rate","T"]):
    print('TAIL',tl,rt,TT,"M",g.M.mean(),"Mex",g.Mex.mean(),"cov ok b/e",(g.b_cov>=g.need-1e-9).sum(),(g.e_cov>=g.need-1e-9).sum(),"all zips",(g.b_cov==1).sum(),(g.e_cov==1).sum(),"prop/eq max",g["prop"].max(),g.eqs.max(),"gap",g.gap.max(),"sla/tail/kap0",g.bind_sla.sum(),g.bind_tail.sum(),g.kap0.sum())
    print(g.groupby("profile")[["M","Mex","b_cov","e_cov","b_viol","e_viol","b_wait","e_wait"]].mean().round(4).join(g.groupby("profile")[["b_vmax","e_vmax"]].max().round(4)).join(g.groupby("profile")[["b_cov","e_cov"]].min().round(3),rsuffix="min").to_string())
print(o.groupby("borough")[["n","N"]].first())
