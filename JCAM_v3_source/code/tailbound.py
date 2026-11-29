import numpy as np
from params import *
from scipy.optimize import minimize_scalar
def mgf_pos(th):  # E exp(th*eta^+) per regime
    return p + (1-p)*(0.5+0.5/(1-th*b))
def bound(z,K,i):
    if z<=0: return 1.0
    f=lambda th: -th*z+np.log((np.linalg.matrix_power(P@np.diag(mgf_pos(th)),K)@np.ones(3))[i])
    r=minimize_scalar(f,bounds=(1e-9,1/b.max()*(1-1e-9)),method='bounded')
    return min(1.0,np.exp(r.fun))
K=10
for G in [200,300,400,500,600,800]:
    print(G,[f"{bound(G-100,K,i):.2e}" for i in range(3)], "  upcross from 0:", [f"{bound(100,K,i):.2e}" for i in range(3)])
