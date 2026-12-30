"""Test with different confidence levels and denser conflict graphs.
The tolerance of a demand point depends on the severity of the call: alpha/2 (levels 1-3), alpha (4-5) and 2 alpha (6 or higher), with alpha that of the profile.
Two incidents are in conflict if they occur in the same dispatch area within --minutes of each other (1 in the paper).
With denser conflicts, the coverage is required on the largest conflict-free subset: k = ceil(beta * m), where m is its size.
There is no reference value here, so both methods are compared with each other. Resumable, one JSON line per instance."""
import argparse, json, os, sys, time
from hetero import *
import SLA_lib2 as L, gurobipy as gp
p=argparse.ArgumentParser()
p.add_argument("--minutes",default="1,5,15"); p.add_argument("--methods",default="G,C"); p.add_argument("--limit",type=float,default=3600)
p.add_argument("--windows",default="wkday_night,wkday_peak,D1_full,D2_full,D3_full,3Days,Week"); p.add_argument("--boroughs",default=",".join(BOROUGHS)); p.add_argument("--profiles",default=",".join(PROFILES))
p.add_argument("--uniform",action="store_true",help="common confidence level (to separate the effect of the conflicts)")
p.add_argument("--out",default=os.path.join(ROOT,"results","harder_instances.jsonl")); a=p.parse_args()
TOL=.01
_edges=L.build_conflict_edges_burst
def largest_compatible(n,E):
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag",0); env.start()
        with gp.Model(env=env) as m:
            m.Params.MIPGap=0; s=m.addVars(n,vtype="B"); m.addConstrs(s[i]+s[j]<=1 for i,j in E); m.setObjective(s.sum(),gp.GRB.MAXIMIZE); m.optimize(); assert m.Status==2; return round(m.ObjVal)
def check(P,S,x):
    """Largest violation of the original constraints by a protected set S and capacities x=mu-Lambda."""
    S=set(map(int,S)); return max([P["k"]-len(S)]+[1 for i,j in P["E"] if i in S and j in S]+[P["pi"]@np.exp(-x*P["D"][i])-P["al"][i] for i in S]+[P["pi"]@(1/x)-P["tail"]])
if __name__=="__main__":
    import signal; signal.signal(signal.SIGINT,signal.SIG_DFL)   # Ctrl+C stops at once, also inside Mosek
    done=set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: q=json.loads(l)
            except ValueError: continue     # line cut by an interruption: the instance is solved again
            if all(q.get(m+"_status") in ("optimal","infeasible","limit") for m in a.methods.split(",")): done.add(tuple(q[k] for k in ("borough","window","profile","minutes","uniform")))
        if not open(a.out).read().endswith("\n"): open(a.out,"a").write("\n")
    import mosek, subprocess, platform
    sc=lambda k:subprocess.run(["sysctl","-n",k],capture_output=True,text=True).stdout.strip()
    meta=dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),args={k:v for k,v in vars(a).items() if k!="out"},model=sc("hw.model"),machine=sc("machdep.cpu.brand_string"),memory_GB=int(sc("hw.memsize") or 0)/2**30,cores=os.cpu_count(),
              python=sys.version.split()[0],gurobi=".".join(map(str,gp.gurobi.version())),mosek=".".join(map(str,mosek.Env.getversion())),numpy=np.__version__)
    open(a.out.replace(".jsonl","_settings.json"),"a").write(json.dumps(meta)+"\n"); print(len(done),"instances already done",flush=True)
    base={}
    for w in a.windows.split(","):
        for b in a.boroughs.split(","):
            for mi in map(int,a.minutes.split(",")):
                L.build_conflict_edges_burst=lambda *x,**k:_edges(*x,**{**k,"window_minutes":mi})
                M=None
                for pr in a.profiles.split(","):
                    if (b,w,pr,mi,a.uniform) in done: continue
                    P=inst(b,w,pr); n=len(P["D"])
                    if a.uniform: P["al"]=np.full(n,PROFILES[pr][1])
                    if M is None: M=largest_compatible(n,P["E"])
                    P["k"]=math.ceil(PROFILES[pr][0]*M-1e-9)
                    o=dict(borough=b,window=w,profile=pr,minutes=mi,uniform=a.uniform,n=n,edges=len(P["E"]),compatible=M,k=P["k"],levels=len(set(P["al"])),load=os.getloadavg()[0],start=time.strftime("%Y-%m-%d %H:%M:%S"))
                    for nm in a.methods.split(","):
                        try: r=benders(P,False,a.limit,TOL,master="gurobi") if nm=="G" else compact(P,a.limit,0,TOL)
                        except Exception as e: r=dict(status="error:"+repr(e)[:120])
                        best=r.pop("best",None); o.update({f"{nm}_{k}":(float(v) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})
                        if best is not None: o["viol"]=float(check(P,*best)); o["protected_low"]=float(np.mean(P["al"][best[0]]<PROFILES[pr][1]))
                    with open(a.out,"a") as f: f.write(json.dumps(o)+"\n")
                    print(time.strftime("%H:%M"),b,w,pr,mi,n,o["edges"],M,{m:(o.get(m+"_status"),round(o.get(m+"_time") or 0,2),o.get(m+"_it")) for m in a.methods.split(",")},flush=True)
