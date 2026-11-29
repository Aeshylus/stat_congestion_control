from solver import *
import numpy as np, time, json
rs=np.array([-20.0,0.0,10.0,40.0])
out={}
for G in [300,400,500]:
    t=time.time(); V,N=solve(10,0.25,G); out[f"G{G}"]=query(V,N,0.25,100,rs).tolist(); print("G",G,time.time()-t,flush=True)
for h in [1.0,0.5,0.25,0.125,0.0625]:
    t=time.time(); V,N=solve(10,h,400); dt=time.time()-t
    q=query(V,N,h,100,rs); out[f"h{h}"]={"q":q.tolist(),"time":dt}
    # also full curve at h for figure: r grid from -100..200 and gap curve at r=0
    if h==0.125:
        rr=np.arange(-60,120.01,0.5); out["curve_r"]={"r":rr.tolist(),"q":query(V,N,h,100,rr).tolist()}
        gg=np.arange(5,300.01,2.5); m=np.round(gg/h).astype(int)
        out["curve_g"]={"g":gg.tolist(),"q":[[float(V[i,mm,mm]) for mm in m] for i in range(3)]}
    print("h",h,dt,q[:,1],flush=True)
    del V
json.dump(out,open("conv.json","w"))
