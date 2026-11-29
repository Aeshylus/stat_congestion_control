import numpy as np, time
from scipy.signal import lfilter
from params import *

def surv(z, bb):  # P(Laplace(0,bb) >= z)
    return np.where(z >= 0, 0.5*np.exp(-np.maximum(z,0)/bb), 1-0.5*np.exp(np.minimum(z,0)/bb))

def e0(d, bb): return -bb*np.expm1(-d/bb)
def e1(d, bb):
    z = d/bb
    return bb*bb*(-np.expm1(-z) - z*np.exp(-z))

def solve(K, h, G, chunk=256, dtype=np.float64, verbose=False):
    """Return V[k] list? -> returns V_K array of shape (3, N+1, N+1): V[i,m,s] = u_K(i, g=m h, r=(s-m)h)."""
    N = int(round(G/h))
    m_idx = np.arange(N+1)
    # source beta(i,m,s)
    def beta_rows(ms):
        g = ms[:,None]*h
        r = (np.arange(N+1)[None,:]-ms[:,None])*h
        out = np.zeros((3,len(ms),N+1))
        for j in range(3):
            sj = (1-p[j])*surv(g-phi[j]*r, b[j])
            for i in range(3):
                out[i] += P[i,j]*sj
        return out
    V = np.zeros((3,N+1,N+1),dtype=dtype)
    for k in range(1,K+1):
        t0=time.time()
        Vn = np.empty_like(V)
        diag = np.array([V[j,m_idx,m_idx] for j in range(3)])  # (3,N+1): V[j,m,m]
        for c0 in range(0,N+1,chunk):
            ms = m_idx[c0:c0+chunk]; R=len(ms)
            acc = beta_rows(ms)
            for i in range(3):
                acc[i] += ((P[i]*p) @ diag[:,ms])[:,None]
            if k>1:
                for j in range(3):
                    bb=b[j]; a=np.exp(-h/bb)
                    # F along ascending x: y_kk=(m-N+kk)h, F[kk]=V[j,N-kk,m]
                    F = V[j,::-1,:][:,ms].T.astype(np.float64)   # (R,N+1)
                    dF = np.diff(F,axis=1)                       # (R,N)
                    E0=e0(h,bb); E1=e1(h,bb)
                    # left accum A_kk = a A_{kk-1} + F_kk E0 - dF_{kk-1}/h E1
                    cl = np.zeros_like(F); cl[:,1:] = F[:,1:]*E0 - dF/h*E1
                    A = lfilter([1.0],[1.0,-a],cl,axis=1)
                    # right accum B_kk = a B_{kk+1} + F_kk E0 + dF_kk/h E1
                    cr = np.zeros_like(F); cr[:,:-1] = F[:,:-1]*E0 + dF/h*E1
                    B = lfilter([1.0],[1.0,-a],cr[:,::-1],axis=1)[:,::-1]
                    # centres for s=0..N : c=phi_j (s-m) h ; position u=(c-y0)/h = phi_j(s-m) - m + N
                    s = np.arange(N+1)[None,:]
                    u = phi[j]*(s-ms[:,None]) - ms[:,None] + N
                    u = np.clip(u, 0, N-1e-12)
                    kk = np.floor(u).astype(np.int64); kk=np.minimum(kk,N-1)
                    d = (u-kk)*h
                    rows = np.arange(R)[:,None]
                    Fk = F[rows,kk]; sl = dF[rows,kk]/h
                    J = (np.exp(-d/bb)*A[rows,kk] + (Fk+sl*d)*e0(d,bb) - sl*e1(d,bb)
                         + (Fk+sl*d)*e0(h-d,bb) + sl*e1(h-d,bb) + np.exp(-(h-d)/bb)*B[rows,kk+1])/(2*bb)
                    for i in range(3):
                        acc[i] += P[i,j]*(1-p[j])*J
            Vn[:,ms,:] = acc
        V = Vn
        if verbose: print(f"  step {k} done {time.time()-t0:.1f}s",flush=True)
    return V, N

def query(V, N, h, g, rs):
    m = int(round(g/h)); out=np.zeros((3,len(rs)))
    for t,r in enumerate(rs):
        l = r/h; s = m + l
        s0=int(np.floor(s)); w=s-s0
        out[:,t] = (1-w)*V[:,m,s0] + w*V[:,m,min(s0+1,N)]
    return out
