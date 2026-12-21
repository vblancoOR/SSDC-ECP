"""Shared helpers: instances, reference values and the convex capacity problem.
Reads SLA_lib2.py (same folder) and ../data/nyc_ems_incidents_2024_2025.csv.gz."""
import os, sys, io, math, contextlib, functools
import numpy as np, pandas as pd, networkx as nx
from scipy.optimize import minimize, milp, LinearConstraint, Bounds
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CSV=os.path.join(ROOT,"data","nyc_ems_incidents_2024_2025.csv.gz")
BOROUGHS=["MANHATTAN","BRONX","BROOKLYN","QUEENS"]
TYPES=["CARDBR","INJURY","SICK","UNC"]
PROFILES={"BAL":(.95,.05,1.10),"COV":(.80,.07,1.15),"HARD":(.90,.02,1.05),
          "REL":(.70,.10,1.25),"TAIL+":(.75,.01,1.00),"TIGHT+":(.80,.05,1.08)}   # beta, alpha, psi
WINDOWS={"wkday_night":("2025-03-03 20:00:00","2025-03-04 08:00:00"),"wkday_peak":("2025-03-03 08:00:00","2025-03-03 20:00:00"),
 "D1_full":("2025-03-01 00:00:00","2025-03-02 00:00:00"),"D2_full":("2025-03-02 00:00:00","2025-03-03 00:00:00"),
 "D3_full":("2025-03-03 00:00:00","2025-03-04 00:00:00"),"3Days":("2025-03-01 20:00:00","2025-03-04 00:00:00"),
 "Week":("2025-03-01 00:00:00","2025-03-08 00:00:00")}
_raw=None
def build(borough,d0,d1):
    """Instance exactly as built by the original code (csv read cached)."""
    global _raw
    import SLA_lib2 as L
    orig=pd.read_csv
    if _raw is None: _raw=orig(CSV,low_memory=False)
    L.pd.read_csv=lambda *a,**k:_raw
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return L.SLAInstance.from_ems_borough(CSV,borough,date_start=d0,date_end=d1)
    finally: L.pd.read_csv=orig
def mis_size(nodes,edges):
    """Maximum independent set size; the graph is sparse so we work by component."""
    G=nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from(edges); tot=0
    for C in nx.connected_components(G):
        H=G.subgraph(C)
        if len(C)==1: tot+=1; continue
        ix={v:i for i,v in enumerate(H)}; A=np.zeros((H.number_of_edges(),len(C)))
        for k,(i,j) in enumerate(H.edges): A[k,ix[i]]=A[k,ix[j]]=1
        r=milp(-np.ones(len(C)),constraints=LinearConstraint(A,-np.inf,1),integrality=np.ones(len(C)),bounds=Bounds(0,1)); tot+=round(-r.fun)
    return tot
def threshold(Delta,edges,k):
    """Largest d such that {Delta>=d} contains an independent set of size k (None if none)."""
    vals=np.unique(Delta)[::-1]
    def ok(d):
        S=set(np.flatnonzero(Delta>=d)); return mis_size(S,[(i,j) for i,j in edges if i in S and j in S])>=k
    if not ok(vals[-1]): return None
    lo,hi=0,len(vals)-1
    while lo<hi:
        m=(lo+hi)//2
        if ok(vals[m]): hi=m
        else: lo=m+1
    return vals[lo]
def capacity_slsqp(pi,Lam,cost,kappa,sla,tail_rhs,eps=1e-6):
    """min c'(Lam+x)-kappa sum log x s.t. sum_r p_r exp(-x_r D)<=alpha for (p,D,alpha) in sla; sum pi/x<=tail_rhs."""
    cost=np.asarray(cost,float); s=kappa/cost
    cons=[]
    for p,D,a in sla:
        p=np.asarray(p,float)
        cons.append(dict(type="ineq",fun=lambda y,p=p,D=D,a=a:np.log(a)-np.log(p@np.exp(-np.exp(y)*D)),
          jac=lambda y,p=p,D=D:(p*np.exp(-np.exp(y)*D)*D*np.exp(y))/(p@np.exp(-np.exp(y)*D))))
    cons.append(dict(type="ineq",fun=lambda y:np.log(tail_rhs)-np.log(pi@np.exp(-y)),jac=lambda y:pi*np.exp(-y)/(pi@np.exp(-y))))
    f=lambda y:cost@np.exp(y)-kappa*y.sum(); g=lambda y:cost*np.exp(y)-kappa
    best=None
    hi=max([1e-3]+[-np.log(a)/D for _,D,a in sla])
    for x0 in (np.maximum(s,hi),np.maximum(s,2*hi),s):
        r=minimize(f,np.log(x0),jac=g,constraints=cons,method="SLSQP",options=dict(maxiter=500,ftol=1e-13))
        if min(c["fun"](r.x) for c in cons)>-1e-7 and (best is None or r.fun<best.fun-1e-12): best=r
    x=np.exp(best.x); return Lam@cost+best.fun,x
def capacity_mosek(pi,Lam,cost,kappa,sla,tail_rhs):
    """Same convex problem solved with Mosek as an exponential cone program.
    min c'(Lam+x)-kappa sum_r log x_r s.t. sum_r p_r exp(-x_r D)<=alpha for (p,D,alpha) in sla, sum_r pi_r/x_r<=tail_rhs.
    Returns the optimal value, x, and the dual values (>=0) of the SLA constraints and of the tail constraint."""
    import mosek.fusion as mf
    pi=np.asarray(pi,float); cost=np.asarray(cost,float); R=len(pi)
    with mf.Model() as M:
        x=M.variable(R,mf.Domain.greaterThan(0.)); nu=M.variable(R); l=M.variable(R); tau=M.variable(R,mf.Domain.greaterThan(0.))
        one=mf.Expr.constTerm(R,1.)
        M.constraint(mf.Expr.hstack(x,one,nu),mf.Domain.inPExpCone())          # nu_r <= log x_r
        M.constraint(mf.Expr.hstack(tau,one,l),mf.Domain.inPExpCone())         # l_r <= log tau_r
        M.constraint(mf.Expr.add(nu,l),mf.Domain.greaterThan(0.))              # with the above: tau_r >= 1/x_r
        ct=M.constraint(mf.Expr.dot(pi,tau),mf.Domain.lessThan(float(tail_rhs)))
        cs=[]
        for p,D,a in sla:
            z=M.variable(R,mf.Domain.greaterThan(0.))
            M.constraint(mf.Expr.hstack(z,one,mf.Expr.mul(-float(D),x)),mf.Domain.inPExpCone())   # z_r >= exp(-D x_r)
            cs.append(M.constraint(mf.Expr.dot(np.asarray(p,float),z),mf.Domain.lessThan(float(a))))
        M.objective(mf.ObjectiveSense.Minimize,mf.Expr.add(float(cost@np.asarray(Lam,float)),mf.Expr.sub(mf.Expr.dot(cost,x),mf.Expr.mul(float(kappa),mf.Expr.sum(nu)))))
        for k in ("intpntCoTolRelGap","intpntCoTolPfeas","intpntCoTolDfeas"): M.setSolverParam(k,1e-12)   # tight: values are compared at 1e-6
        M.solve()
        if M.getPrimalSolutionStatus()!=mf.SolutionStatus.Optimal: raise RuntimeError("Mosek subproblem: "+str(M.getProblemStatus()))
        lam=np.array([-c.dual()[0] for c in cs]); return M.primalObjValue(),np.array(x.level()),np.maximum(lam,0.),max(-ct.dual()[0],0.)
def capacity(pi,Lam,cost,kappa,sla,tail_rhs):
    """Value and capacities of the convex problem (solved with Mosek)."""
    v,x,_,_=capacity_mosek(pi,Lam,cost,kappa,sla,tail_rhs); return v,x
def cvar_gamma(v,b):
    q=np.quantile(v,b); return v[v>=q].mean()
