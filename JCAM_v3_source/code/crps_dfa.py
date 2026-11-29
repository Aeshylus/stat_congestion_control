import numpy as np, json
from params import *
from scipy.integrate import quad
rng=np.random.default_rng(11)
# ---------- closed-form CRPS ----------
def EabsLap(d,bb): d=abs(d); return d+bb*np.exp(-d/bb)            # E|mu+eps - y|, d=mu-y
def EabsDiffLap(d,b1,b2):                                          # E|X-X'|, X~Lap(mu1,b1), X'~Lap(mu2,b2), d=mu1-mu2
    d=abs(d)
    if abs(b1-b2)<1e-9*max(b1,b2):
        bb=b1; return d+np.exp(-d/bb)*(1.5*bb+0.5*d)
    return d+(b1**3*np.exp(-d/b1)-b2**3*np.exp(-d/b2))/(b1**2-b2**2)
def crps_closed(v,mu,y):
    # mixture: sum_j v_j [p_j delta0 + (1-p_j) Lap(mu_j,b_j)]
    comps=[]  # (weight, type, mu, b)
    for j in range(3):
        comps.append((v[j]*p[j],'a',0.0,0.0)); comps.append((v[j]*(1-p[j]),'l',mu[j],b[j]))
    t1=sum(w*(abs(y) if ty=='a' else EabsLap(m-y,bb)) for w,ty,m,bb in comps)
    t2=0.0
    for w1,t1y,m1,b1 in comps:
        for w2,t2y,m2,b2 in comps:
            if t1y=='a' and t2y=='a': e=0.0
            elif t1y=='a': e=EabsLap(m2,b2)
            elif t2y=='a': e=EabsLap(m1,b1)
            else: e=EabsDiffLap(m1-m2,b1,b2)
            t2+=w1*w2*e
    return t1-0.5*t2
def cdf(x,v,mu):
    F=0.0
    for j in range(3):
        z=x-mu[j]; L=0.5*np.exp(z/b[j]) if z<0 else 1-0.5*np.exp(-z/b[j])
        F+=v[j]*(p[j]*(x>=0)+(1-p[j])*L)
    return F
def crps_num(v,mu,y):
    f=lambda x:(cdf(x,v,mu)-(x>=y))**2
    pts=sorted(set([0.0,y]+list(mu)))
    lo,hi=min(pts)-400,max(pts)+400
    edges=[lo]+pts+[hi]; s=0.0
    for a,c in zip(edges[:-1],edges[1:]):
        if c>a: s+=quad(f,a,c,limit=400,epsabs=1e-13,epsrel=1e-12)[0]
    return s
errs=[]
for t in range(200):
    v=rng.dirichlet(np.ones(3)); r=rng.normal(0,15); mu=phi*r; y=rng.choice([0.0,rng.laplace(0,10)])
    errs.append(abs(crps_closed(v,mu,y)-crps_num(v,mu,y)))
print("CRPS max abs err", max(errs))
# ---------- ergodicity / long-run variance / DFA ----------
pi=stationary(P)
def sim(T,n):
    cumP=np.cumsum(P,1); S=rng.choice(3,size=n,p=pi); r=np.zeros(n); out=np.empty((T,n))
    for t in range(T+200):
        u=rng.random(n); S=(u[:,None]>cumP[S]).sum(1)
        x=np.where(rng.random(n)<p[S],0.0,phi[S]*r+rng.laplace(0,1,n)*b[S]); r=x
        if t>=200: out[t-200]=x
    return out
R=sim(3629,400)            # 400 synthetic calls of mean held-out length
def dfa(x,scales):
    y=np.cumsum(x-x.mean()); F=[]
    for s in scales:
        n=len(y)//s; seg=y[:n*s].reshape(n,s); t=np.arange(s)
        A=np.vstack([t,np.ones(s)]).T; coef,res,_,_=np.linalg.lstsq(A,seg.T,rcond=None)
        fit=(A@coef).T; F.append(np.sqrt(np.mean((seg-fit)**2)))
    return np.polyfit(np.log(scales),np.log(F),1)[0]
scales=np.unique(np.round(np.logspace(np.log10(16),np.log10(512),12)).astype(int))
a_inc=[dfa(R[:,k],scales) for k in range(R.shape[1])]
a_lev=[dfa(np.cumsum(R[:,k]),scales) for k in range(R.shape[1])]
lev=np.cumsum(R,0)
def acf(x,l): x=x-x.mean(); return np.dot(x[:-l],x[l:])/np.dot(x,x)
acf_lev=[np.median([acf(lev[:,k],l) for k in range(lev.shape[1])]) for l in (1,10)]
acf_inc=[np.median([acf(R[:,k],l) for k in range(R.shape[1])]) for l in (1,2)]
# long-run variance of increments via batch means on long path
L=sim(200000,8); bm=L.reshape(-1,1000,8).sum(1); lrv=np.var(bm)/1000; var1=np.var(L)
out=dict(crps_err=max(errs),pi=pi.tolist(),alpha_inc_median=float(np.median(a_inc)),alpha_lev_median=float(np.median(a_lev)),
         acf_lev=acf_lev,acf_inc=acf_inc,lrv=float(lrv),var1=float(var1),scales=scales.tolist())
print(out); json.dump(out,open("crps_dfa.json","w"))
