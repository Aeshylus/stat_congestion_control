import numpy as np
P = np.array([[.98587,.01353,.00060],[.01069,.97706,.01225],[.00188,.08710,.91103]])
P = P/P.sum(1,keepdims=True)
p   = np.array([0.132,0.115,0.187])
phi = np.array([-0.504,-0.400,-0.012])
b   = np.array([0.80,2.18,20.01])
kappa = np.max(np.abs(phi))
def stationary(P):
    w,v = np.linalg.eig(P.T); i=np.argmin(abs(w-1)); pi=np.real(v[:,i]); return pi/pi.sum()
