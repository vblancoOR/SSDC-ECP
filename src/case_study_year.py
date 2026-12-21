"""Case study with the full 2025 data (no conflicts): historical benchmark, optimized design and budget-matched baselines, by borough and profile."""
from common import *
from scipy.optimize import brentq
rows=[]; 
for b in BOROUGHS:
    I=build(b,"2025-01-01 00:00:00","2026-01-01 00:00:00").data; D=I.t_ub-I.t; n=len(D); L=I.Lambda; mh=I.mu_hat; pi=I.pi; hx=mh-L
    df=lambda x:1-np.exp(-np.outer(np.maximum(D,0),x))@pi
    print(b,n,"cost hist",mh.sum(),"hist sojourn",pi@(1/hx),"s_r",1/hx,"D<=0:",(D<=0).sum(),"D<5:",(D<5).mean())
    for p,(beta,al,psi) in PROFILES.items():
        k=math.ceil(beta*n); d=np.sort(D)[::-1][k-1]; K=math.ceil((1-beta)*n); G=psi*cvar_gamma(I.t_ub,beta); tail=G-np.sort(I.t)[-K:].mean()
        v,x=capacity(pi,L,np.ones(4),.1,[(pi,d,al)],tail); C=(L+x).sum()
        req=brentq(lambda y:np.exp(-y*d)-al,1e-9,50)
        base=dict(borough=b,profile=p,d=d,need=req,sla=bool(pi@np.exp(-x*d)>al*(1-1e-4)),tail=bool(pi@(1/x)>tail*(1-1e-4)),v=v)
        def rep(name,x): rows.append(dict(base,design=name,cost=100*((L+x).sum()/mh.sum()-1),soj=pi@(1/x),cong=100*((L/(L+x)).mean()/(L/mh).mean()-1),cover=(df(x)>=1-al).mean(),x=np.round(x,4)))
        rep("hist",hx); rep("opt",x); rep("prop",mh*C/mh.sum()-L); rep("mean-opt",np.sqrt(pi)/np.sqrt(pi).sum()*(C-L.sum()))
d=pd.DataFrame(rows); d.to_csv(os.path.join(ROOT,"results","case_study_year.csv"),index=False); pd.set_option("display.width",250)
print(d.to_string())
