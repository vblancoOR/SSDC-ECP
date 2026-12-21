"""Benchmark of the paper (168 instances: 4 boroughs x 7 windows x 6 profiles).
For each instance: reference value (threshold + convex program), decomposition with optimality cuts only (B, the method of the paper),
decomposition with singleton inequalities (S, not reported in the paper) and compact formulation (C).
Tolerance 1%, time limit per method and instance in computing time (sleep does not count).
Resumable: one JSON line per finished instance is appended to the output; finished instances are skipped.

Defaults: one instance at a time, Mosek with its default number of threads (the settings of the runs reported in the paper, on a Mac Studio with Apple M1 Max).
"""
import argparse, json, os, platform, time, sys
from hetero import *
p=argparse.ArgumentParser()
p.add_argument("--limit",type=float,default=3600); p.add_argument("--out",default=os.path.join(ROOT,"results","benchmark_first_run.jsonl"))
p.add_argument("--jobs",type=int,default=1,help="instances solved at the same time")
p.add_argument("--threads",type=int,default=0,help="Mosek threads for the compact formulation (0 = Mosek default, all cores)")
p.add_argument("--windows",default="wkday_night,wkday_peak,D1_full,D2_full,D3_full,3Days,Week")
p.add_argument("--boroughs",default=",".join(BOROUGHS)); p.add_argument("--profiles",default=",".join(PROFILES))
a=p.parse_args()
TOL=.01
def cut_short(r,LIM):
    return any(r.get(m+"_status")=="limit" and r.get(m+"_time",0)<.99*LIM for m in "SBC")
def job(x):
    b,w,pr=x; P=inst(b,w,pr); P["al"]=np.full(len(P["D"]),PROFILES[pr][1])
    o=dict(borough=b,window=w,profile=pr,n=len(P["D"]),edges=len(P["E"]),k=P["k"],load=os.getloadavg()[0],start=time.strftime("%Y-%m-%d %H:%M:%S"))
    d=threshold(P["D"],P["E"],P["k"]); o["exact"]=None if d is None or d<=0 else float(capacity(P["pi"],P["Lam"],np.ones(4),KAP,[(P["pi"],d,PROFILES[pr][1])],P["tail"])[0])
    for nm,f in (("S",lambda:benders(P,True,a.limit,TOL)),("B",lambda:benders(P,False,a.limit,TOL)),("C",lambda:compact(P,a.limit,a.threads,TOL))):
        try: r=f()
        except Exception as e: r=dict(status="error:"+repr(e)[:120])
        r.pop("best",None); o.update({f"{nm}_{k}":(float(v) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})
    return o
if __name__=="__main__":
    import scipy, mosek, subprocess
    from multiprocessing import Pool
    meta=dict(started=time.strftime("%Y-%m-%d %H:%M:%S"),args=vars(a),host=platform.node(),machine=subprocess.run(["sysctl","-n","machdep.cpu.brand_string"],capture_output=True,text=True).stdout.strip(),
              memory_GB=int(subprocess.run(["sysctl","-n","hw.memsize"],capture_output=True,text=True).stdout or 0)/2**30,cores=os.cpu_count(),python=sys.version.split()[0],
              mosek=".".join(map(str,mosek.Env.getversion())),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__)
    open(a.out.replace(".jsonl","")+"_settings.json","a").write(json.dumps(meta)+"\n"); print(meta,flush=True)
    done=set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try: r=json.loads(l)
            except ValueError: continue
            if cut_short(r,a.limit): continue
            if not any(str(r.get(m+"_status","error")).startswith("error") for m in "SBC"): done.add((r["borough"],r["window"],r["profile"]))
    J=[(b,w,pr) for w in a.windows.split(",") for b in a.boroughs.split(",") for pr in a.profiles.split(",") if (b,w,pr) not in done]
    print(len(done),"done,",len(J),"to run",flush=True)
    with Pool(a.jobs) as q, open(a.out,"a") as f:
        for i,o in enumerate(q.imap(job,J,chunksize=1),1):
            f.write(json.dumps(o)+"\n"); f.flush()
            print(time.strftime("%H:%M"),i,len(J),o["borough"],o["window"],o["profile"],o["n"],{m:(o.get(m+"_status"),round(o.get(m+"_time") or 0,1)) for m in "SBC"},flush=True)
