"""Heterogeneous confidence levels: compact MIECP vs corrected decomposition, with/without singleton inequalities."""
from common import *
import time, sys, mosek.fusion as mf
from scipy.optimize import nnls
from scipy import sparse as sp
KAP=.1
def tailmean(t,g): K=max(1,math.ceil((1-g)*len(t)-1e-9)); return np.sort(t)[-K:].mean()
def inst(b,w,p):
    import SLA_lib2
    I=build(b,*WINDOWS[w]); d=I.data; beta,al,psi=PROFILES[p]
    import common
    raw=common._raw
    # severity aligned with the instance: rebuild by matching the filters used in from_ems_borough
    df=raw.copy(); dt=pd.to_datetime(df.INCIDENT_DATETIME,errors="coerce"); d0,d1=map(pd.Timestamp,WINDOWS[w])
    df=df[(dt>=d0)&(dt<d1)]; T=pd.to_numeric(df.TOTAL_INCIDENT_TIME_SECONDS); df=df[T<=T.quantile(.95)]
    df=df[df.BOROUGH.str.upper()==b]; tv=pd.to_numeric(df.INCIDENT_TRAVEL_TM_SECONDS_QY); df=df[tv>=.01]
    df=df[df.INITIAL_CALL_TYPE.isin(TYPES)]
    sev=pd.to_numeric(df.INITIAL_SEVERITY_LEVEL_CODE).to_numpy(); assert len(sev)==len(d.t) and np.allclose(df.INCIDENT_TRAVEL_TM_SECONDS_QY.astype(float)/60,d.t)
    a=al*np.where(sev<=3,.5,np.where(sev<=5,1.,2.))
    G=psi*cvar_gamma(d.t_ub,beta)
    return dict(pi=d.pi,Lam=d.Lambda,D=d.t_ub-d.t,al=a,E=d.conflicts,k=math.ceil(beta*len(a)),tail=G-tailmean(d.t,beta),sev=sev)
def sub(S,P):
    """Theta(S) solved with Mosek. Only non-dominated rows matter (common weights). The multipliers of the cut are the dual values of the SLA constraints."""
    D,al=P["D"],P["al"]; o=S[np.lexsort((al[S],D[S]))]; nd=[];m=np.inf
    for a in o:
        if al[a]<m: nd.append(a); m=al[a]
    v,x,lam,_=capacity_mosek(P["pi"],P["Lam"],np.ones(4),KAP,[(P["pi"],D[a],al[a]) for a in nd],P["tail"])
    act=[a for a,l in zip(nd,lam) if l>0]; lam=np.array([l for l in lam if l>0])
    return v,x,act,lam
def benders(P,single,limit,tol=1e-4,master="highs",threads=0):
    if master=="gurobi": return benders_gurobi(P,single,limit,tol,threads)
    t0=time.perf_counter(); n=len(P["D"]); D,al=P["D"],P["al"]
    v0,_=capacity(P["pi"],P["Lam"],np.ones(4),KAP,[],P["tail"])
    rows=[];lo=[]
    def add(ix,val,lb): rows.append((ix,val)); lo.append(lb)
    add(list(range(n)),[1.]*n,P["k"])
    for i,j in P["E"]: add([i,j],[-1.,-1.],-1)
    if single:
        memo={}
        for a in range(n):
            key=(D[a],al[a])
            if key not in memo:
                need=-np.log(al[a])/D[a]
                memo[key]=v0 if P["pi"]@np.exp(-KAP*np.ones(4)*D[a])<=al[a] else sub(np.array([a]),P)[0]
            if memo[key]>v0+1e-9: add([n,a],[1.,-(memo[key]-v0)],v0)
    ub=np.inf;lb=v0;it=0;best=None; tM=0
    while time.perf_counter()-t0<limit:
        ri=np.concatenate([[i]*len(r[0]) for i,r in enumerate(rows)]);ci=np.concatenate([r[0] for r in rows]);va=np.concatenate([r[1] for r in rows])
        A=sp.csr_matrix((va,(ri,ci)),shape=(len(rows),n+1)); tm=time.perf_counter()
        r=milp(np.r_[np.zeros(n),1.],constraints=LinearConstraint(A,np.array(lo),np.inf),integrality=np.r_[np.ones(n),0],bounds=Bounds(np.r_[np.zeros(n),v0],np.r_[np.ones(n),np.inf]),options=dict(mip_rel_gap=tol/10,time_limit=max(1,limit-(tm-t0))))
        tM+=time.perf_counter()-tm
        if r.status==2: return dict(status="infeasible",time=time.perf_counter()-t0,ub=np.nan,lb=np.nan,it=it)
        if r.x is None: break
        lb=max(lb,r.mip_dual_bound); S=np.flatnonzero(r.x[:n]>.5); v,x,act,lam=sub(S,P); it+=1
        if v<ub: ub=v;best=(S,x)
        if (ub-lb)/abs(ub)<=tol: break
        add([n]+list(act),[1.]+[-l*(1-al[a]) for a,l in zip(act,lam)],v-sum(l*(1-al[a]) for a,l in zip(act,lam)))
    return dict(status="optimal" if (ub-lb)/abs(ub)<=tol else "limit",time=time.perf_counter()-t0,ub=ub,lb=lb,it=it,tM=tM,best=best)
def benders_gurobi(P,single,limit,tol=1e-4,threads=0):
    """Same algorithm as benders(), with the master problem solved by Gurobi.
    The master model is kept between iterations and each optimality cut is added to it."""
    import gurobipy as gp
    t0=time.perf_counter(); n=len(P["D"]); D,al=P["D"],P["al"]
    v0,_=capacity(P["pi"],P["Lam"],np.ones(4),KAP,[],P["tail"])
    env=gp.Env(empty=True); env.setParam("OutputFlag",0); env.start()
    m=gp.Model(env=env); m.Params.MIPGap=tol/10; m.Params.Threads=threads
    s=m.addMVar(n,vtype="B"); th=m.addVar(lb=v0); m.setObjective(th)
    m.addConstr(s.sum()>=P["k"])
    for i,j in P["E"]: m.addConstr(s[i]+s[j]<=1)
    if single:
        memo={}
        for a in range(n):
            key=(D[a],al[a])
            if key not in memo:
                memo[key]=v0 if P["pi"]@np.exp(-KAP*np.ones(4)*D[a])<=al[a] else sub(np.array([a]),P)[0]
            if memo[key]>v0+1e-9: m.addConstr(th-(memo[key]-v0)*s[a]>=v0)
    ub=np.inf;lb=v0;it=0;best=None; tM=0
    try:
        while time.perf_counter()-t0<limit:
            tm=time.perf_counter(); m.Params.TimeLimit=max(1,limit-(tm-t0)); m.optimize(); tM+=time.perf_counter()-tm
            if m.Status==gp.GRB.INFEASIBLE: return dict(status="infeasible",time=time.perf_counter()-t0,ub=np.nan,lb=np.nan,it=it)
            if m.SolCount==0: break
            lb=max(lb,m.ObjBound); S=np.flatnonzero(s.X>.5); v,x,act,lam=sub(S,P); it+=1
            if v<ub: ub=v;best=(S,x)
            if (ub-lb)/abs(ub)<=tol: break
            co=[l*(1-al[a]) for a,l in zip(act,lam)]
            m.addConstr(th-gp.quicksum(c*s[a] for a,c in zip(act,co))>=v-sum(co))
    finally:
        m.dispose(); env.dispose()
    return dict(status="optimal" if (ub-lb)/abs(ub)<=tol else "limit",time=time.perf_counter()-t0,ub=ub,lb=lb,it=it,tM=tM,best=best)
def compact(P,limit,threads=0,tol=1e-4):
    """Corrected compact MIECP (nu, ell free)."""
    n=len(P["D"]);R=4;D,al,pi=P["D"],P["al"],P["pi"]; M=mf.Model(); 
    with M:
        x=M.variable(R,mf.Domain.greaterThan(1e-6)); s=M.variable(n,mf.Domain.binary()); z=M.variable([n,R],mf.Domain.greaterThan(0.)); nu=M.variable(R,mf.Domain.unbounded()); l=M.variable(R,mf.Domain.unbounded()); tau=M.variable(R,mf.Domain.greaterThan(0.))
        X=mf.Var.repeat(x.reshape([1,R]),n); 
        u=mf.Expr.mulElm(mf.Matrix.dense(-np.outer(D,np.ones(R))),X)
        Sx=mf.Var.repeat(s.reshape([n,1]),R,1)
        M.constraint(mf.Expr.hstack(mf.Expr.flatten(z),mf.Expr.flatten(Sx),mf.Expr.flatten(u)),mf.Domain.inPExpCone())
        M.constraint(mf.Expr.sub(mf.Expr.mul(z,pi),mf.Expr.mulElm(al-1,s)),mf.Domain.lessThan(1.))
        M.constraint(mf.Expr.sum(s),mf.Domain.greaterThan(P["k"]))
        for i,j in P["E"]: M.constraint(mf.Expr.add(s.index(i),s.index(j)),mf.Domain.lessThan(1.))
        one=mf.Expr.constTerm(R,1.)
        M.constraint(mf.Expr.hstack(x,one,nu),mf.Domain.inPExpCone()); M.constraint(mf.Expr.hstack(tau,one,l),mf.Domain.inPExpCone()); M.constraint(mf.Expr.add(nu,l),mf.Domain.greaterThan(0.))
        M.constraint(mf.Expr.dot(pi,tau),mf.Domain.lessThan(P["tail"]))
        M.objective(mf.ObjectiveSense.Minimize,mf.Expr.add(float(P["Lam"].sum()),mf.Expr.sub(mf.Expr.sum(x),mf.Expr.mul(KAP,mf.Expr.sum(nu)))))
        M.setSolverParam("mioTolRelGap",tol);M.setSolverParam("numThreads",threads)
        M.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible); t0=time.perf_counter()
        # limit in computing time: perf_counter stops while the Mac sleeps, mioMaxTime does not
        import threading; ev=threading.Event()
        def watch():
            while not ev.wait(.2):
                if time.perf_counter()-t0>limit: M.breakSolver(); return
        w=threading.Thread(target=watch,daemon=True); w.start()
        try: M.solve()
        finally: ev.set(); w.join()
        t=time.perf_counter()-t0
        try: ub=M.primalObjValue()
        except Exception: ub=np.nan
        lb=M.getSolverDoubleInfo("mioObjBound"); st=str(M.getProblemStatus())
    ok=np.isfinite(ub) and (ub-lb)/abs(ub)<=tol*1.01
    return dict(status="optimal" if ok else ("infeasible" if "Infeasible" in st else "limit"),time=t,ub=ub,lb=lb)
def run(a):
    b,w,p,LIM=a; P=inst(b,w,p); o=dict(borough=b,window=w,profile=p,n=len(P["D"]),edges=len(P["E"]),n_hi=int((P["sev"]<=3).sum()))
    for nm,f in (("S",lambda:benders(P,True,LIM)),("B",lambda:benders(P,False,LIM)),("C",lambda:compact(P,LIM))):
        try: r=f()
        except Exception as e: r=dict(status="error:"+str(e)[:80])
        r.pop("best",None); o.update({f"{nm}_{k}":v for k,v in r.items()})
    print(o,flush=True); return o
if __name__=="__main__":
    from multiprocessing import Pool
    LIM=float(sys.argv[1]); W=sys.argv[2].split(","); out=sys.argv[3]; np_=int(sys.argv[4])
    J=[(b,w,p,LIM) for w in W for b in BOROUGHS for p in ("BAL","HARD","TAIL+")]
    with Pool(np_) as q: pd.DataFrame(q.map(run,J,chunksize=1)).to_csv(out,index=False)
