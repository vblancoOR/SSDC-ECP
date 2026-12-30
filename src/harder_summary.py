"""Summary of the test with different confidence levels and denser conflicts, from results/harder_decomposition.jsonl and results/harder_compact.jsonl."""
import os, sys, pandas as pd
R=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"results")
K=["borough","window","profile","minutes"]; short=sys.argv[1:]==["status"]
def read(f):
    p=os.path.join(R,f)
    if not os.path.exists(p) or not os.path.getsize(p): return None
    import json; o=[]
    for l in open(p):
        try: o.append(json.loads(l))
        except ValueError: pass
    return pd.DataFrame(o).drop_duplicates(K,keep="last")
g=read("harder_decomposition.jsonl"); c=read("harder_compact.jsonl")
print("decomposition:",0 if g is None else len(g),"of 672 instances | compact formulation:",0 if c is None else len(c),"of 144")
if c is not None: print("compact so far:",c.C_status.value_counts().to_dict(),"| hours:",round(c.C_time.sum()/3600,2))
if short or g is None: sys.exit()
print("\nDecomposition, by conflict window (minutes)"); print(g.groupby("minutes").agg(instances=("n","size"),solved=("G_status",lambda s:(s=="optimal").sum()),max_conflicts=("edges","max"),median_time=("G_time","median"),max_time=("G_time","max"),max_iterations=("G_it","max")).round(3).to_string())
print("Largest violation of a constraint:",g.viol.max())
if c is None: sys.exit()
m=c.merge(g[K+["G_status","G_time","G_ub","G_lb"]],on=K); m["gap"]=100*(m.C_ub-m.C_lb)/m.C_ub.abs()
print("\nBoth methods, conflicts within",sorted(map(int,m.minutes.unique())),"minutes, by scenario")
print(m.groupby("window").agg(instances=("n","size"),n=("n","mean"),compact_solved=("C_status",lambda s:(s=="optimal").sum()),compact_median=("C_time","median"),decomposition_solved=("G_status",lambda s:(s=="optimal").sum()),decomposition_median=("G_time","median"),decomposition_max=("G_time","max")).round(2).to_string())
s=m[m.C_status=="optimal"]; u=m[m.C_status=="limit"]
print("Median ratio of times (solved by both):",round((s.C_time/s.G_time).median(),1))
if len(u): print("Unsolved by the compact formulation:",len(u),"average gap (%):",round(u.gap.mean(),1),"without solution:",int(u.C_ub.isna().sum()))
bad=m[(m.G_lb>m.C_ub*(1+1e-6))|(m.C_lb>m.G_ub*(1+1e-6))]
print("Instances where the bounds of the two methods contradict each other (must be 0):",len(bad))
other=pd.concat([g[~g.G_status.isin(["optimal"])],c[~c.C_status.isin(["optimal","limit"])]]); print("Instances with errors or infeasible (must be 0):",len(other))
m.to_csv(os.path.join(R,"harder_comparison.csv"),index=False)
