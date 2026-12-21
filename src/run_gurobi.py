"""Reruns only the decomposition (B, the method of the paper) with the master problems solved by Gurobi
and the subproblems solved by Mosek (cuts from its dual values), and recomputes the reference values with Mosek.
The compact formulation is taken from results.jsonl, which is not modified.
Output: results_gurobi_mosek.jsonl (G_* = decomposition, exact = reference value), one line per instance, resumable.
Then writes results_merged.jsonl, equal to results.jsonl with B_* and exact replaced by this run
(the first values are kept as H_* and exact_slsqp), which the figure scripts read."""
import argparse, json, os, platform, time, sys
from hetero import *
p=argparse.ArgumentParser()
p.add_argument("--limit",type=float,default=3600); p.add_argument("--src",default=os.path.join(ROOT,"results","benchmark_first_run.jsonl"))
p.add_argument("--out",default=os.path.join(ROOT,"results","benchmark_decomposition.jsonl")); p.add_argument("--merged",default=os.path.join(ROOT,"results","benchmark.jsonl"))
p.add_argument("--threads",type=int,default=0,help="Gurobi threads (0 = Gurobi default, all cores)")
p.add_argument("--windows",default=None); p.add_argument("--boroughs",default=None); p.add_argument("--profiles",default=None)
a=p.parse_args()
TOL=.01
def key(r): return (r["borough"],r["window"],r["profile"])
if __name__=="__main__":
    import gurobipy as gp, scipy, mosek, subprocess
    src=[json.loads(l) for l in open(a.src)]
    sel=lambda r:all(v is None or r[f] in v.split(",") for f,v in (("window",a.windows),("borough",a.boroughs),("profile",a.profiles)))
    meta=dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),args=vars(a),host=platform.node(),
              machine=subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip(),
              cores=os.cpu_count(),python=sys.version.split()[0],gurobi=".".join(map(str,gp.gurobi.version())),
              mosek=".".join(map(str,mosek.Env.getversion())),scipy=scipy.__version__,numpy=np.__version__)
    open(a.out.replace(".jsonl","")+"_settings.json","a").write(json.dumps(meta)+"\n"); print(meta,flush=True)
    done={}
    if os.path.exists(a.out):
        for l in open(a.out):
            try: r=json.loads(l)
            except ValueError: continue
            if r.get("G_status")=="limit" and r.get("G_time",0)<.99*a.limit: continue
            if not str(r.get("G_status","error")).startswith("error"): done[key(r)]=r
    J=[r for r in src if sel(r) and key(r) not in done]
    print(len(done),"done,",len(J),"to run",flush=True)
    with open(a.out,"a") as f:
        for i,r0 in enumerate(J,1):
            b,w,pr=key(r0); P=inst(b,w,pr); P["al"]=np.full(len(P["D"]),PROFILES[pr][1])
            o=dict(borough=b,window=w,profile=pr,n=len(P["D"]),load=os.getloadavg()[0],start=time.strftime("%Y-%m-%d %H:%M:%S"))
            d=threshold(P["D"],P["E"],P["k"]); o["exact"]=None if d is None or d<=0 else float(capacity(P["pi"],P["Lam"],np.ones(4),KAP,[(P["pi"],d,PROFILES[pr][1])],P["tail"])[0])
            try: g=benders(P,False,a.limit,TOL,master="gurobi",threads=a.threads)
            except Exception as e: g=dict(status="error:"+repr(e)[:120])
            g.pop("best",None); o.update({f"G_{k}":(float(v) if isinstance(v,(float,np.floating)) else v) for k,v in g.items()})
            f.write(json.dumps(o)+"\n"); f.flush(); done[key(o)]=o
            print(time.strftime("%H:%M"),i,len(J),b,w,pr,o["n"],"gurobi",o.get("G_status"),round(o.get("G_time") or 0,2),"s, HiGHS",r0.get("B_status"),round(r0.get("B_time") or 0,2),"s",flush=True)
    with open(a.merged,"w") as f:
        for r in src:
            g=done.get(key(r)); m=dict(r)
            for k in [k for k in r if k.startswith("B_")]: m["H_"+k[2:]]=r[k]
            m["exact_slsqp"]=r.get("exact")
            if g is not None:
                for k in [k for k in m if k.startswith("B_")]: del m[k]
                m.update({"B_"+k[2:]:v for k,v in g.items() if k.startswith("G_")}); m["exact"]=g.get("exact")
            f.write(json.dumps(m)+"\n")
    print("wrote",a.merged,"with",sum(key(r) in done for r in src),"of",len(src),"instances from Gurobi")
