import numpy as np
from params import *
def mc(i, r0, g, K, M, rng, omega=None, alpha=0.0, batch=2_000_000):
    """Plain MC if omega None and alpha=0; else IS with transition tilt omega and positive-innovation tilt theta_j=alpha/b_j.
       Returns mean, standard error, and per-path second moment."""
    Pt = P if omega is None else (P*omega)/ (P*omega).sum(1,keepdims=True)
    cumP = np.cumsum(Pt,1)
    s1=s2=0.0; n=0
    while n < M:
        m = min(batch, M-n)
        S = np.full(m,i); r=np.full(m,float(r0)); cum=np.zeros(m); lr=np.ones(m)
        alive=np.ones(m,bool); Z=np.zeros(m)
        for k in range(K):
            u = rng.random(m)
            Sn = (u[:,None] > cumP[S]).sum(1)
            lr *= P[S,Sn]/Pt[S,Sn]
            atom = rng.random(m) < p[Sn]
            bb=b[Sn]
            if alpha>0:
                pos = rng.random(m)<0.5
                e = rng.exponential(1.0,m)
                eps = np.where(pos, e*bb/(1-alpha), -e*bb)
                lr *= np.where(~atom & pos, np.exp(-alpha*eps/bb)/(1-alpha), 1.0)
            else:
                eps = rng.laplace(0,1,m)*bb
            x = np.where(atom, 0.0, phi[Sn]*r + eps)
            cum += x; r=x; S=Sn
            hit = alive & (cum >= g)
            Z[hit] = lr[hit]; alive &= ~hit
        s1+=Z.sum(); s2+=(Z*Z).sum(); n+=m
    mean=s1/M; var=s2/M-mean**2
    return mean, np.sqrt(var/M), s2/M
if __name__=="__main__":
    rng=np.random.default_rng(1)
    for i in range(3):
        for r0 in [-20.0,0.0,10.0,40.0]:
            m,se,_=mc(i,r0,100,10,4_000_000,rng)
            print(i,r0,f"{m:.6f} +- {se:.6f}")
