import numpy as np, json, time
from mc import mc
rng=np.random.default_rng(7)
om=np.array([1,5,100.]); al=0.35
o=json.load(open('conv.json'))
rs=[-20.0,0.0,10.0,40.0]
res={"is":[], "time_plain_500k":None}
for i in range(3):
    row=[]
    for r0 in rs:
        m,se,s2=mc(i,r0,100,10,10_000_000,rng,omega=om,alpha=al)
        row.append([m,se]); print(i,r0,m,se,flush=True)
    res["is"].append(row)
t=time.time(); mc(0,0.0,100,10,500_000,rng); res["time_plain_500k"]=time.time()-t
# efficiency vs threshold, start r=0
eff=[]
for g in [100,150,200,300,400]:
    for i in range(3):
        for a in sorted(set([0.35, max(0.0,1-10*20.01/g)])):
            m,se,s2=mc(i,0.0,g,10,1_000_000,rng,omega=om,alpha=a)
            eff.append(dict(g=g,i=i,alpha=a,q=m,relvar_is=s2/m**2-1,relvar_mc=(1-m)/m))
            print(eff[-1],flush=True)
res["eff"]=eff
json.dump(res,open("isref.json","w"))
