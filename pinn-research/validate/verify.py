from model import *
from reference import reference
import csv
with open('cases.csv','w') as f:
 w=csv.writer(f);w.writerow(['family','split','id','location','left_parameter'])
 for j,name in enumerate(families):
    seen=set()
    for split in ['train','cal','test']:
        for i,(p,L) in enumerate(bank(j,split)):
            assert (p,L) not in seen
            seen.add((p,L))
            w.writerow([name,split,i,p,L])
            y,s=reference(j,np.array([0.,1.]),p,L)
            assert p+.2*s+.04<1
            states,_=reference(j,p+.2*s+np.array([-1e-10,1e-10]),p,L)
            U,F,_,_,e,q,_,_=maps(states,name)
            assert abs(np.diff(F-s*U,axis=0)).max()<1e-7
            assert (np.diff(q-s*e)<=1e-7).all()
            if j==0:
                z=np.array([.85,1,1.15])
                v=reference(j,p+.2*z,p,L)[0][:,0]
                assert np.allclose(2*v*(1-v)/(v*v+(1-v)**2)**2,z)
            # Independent integral check at t = 0.20, midpoint quadrature
            x=(np.arange(6000)+.5)/6000
            I=maps(reference(j,x,p,L)[0],name)[0].mean(0)
            initial,flux=maps(y,name)[:2]
            assert abs(I-(p*initial[0]+(1-p)*initial[1]+.2*(flux[0]-flux[1]))).max()<.00045
    print(name,len(seen),'distinct cases. Jump, entropy sign and integral checks passed.')
