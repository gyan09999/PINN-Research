from model import *
from reference import reference
import csv
def refit(pair):
    i,j=pair
    with threadpool_limits(1):
        _,loss=setup(0)
        w=lambda s:np.random.default_rng(s).normal(0,.3,81)
        z=np.r_[w(i)[:64],w(j)[64:]]
        r=minimize(loss,z,args=(1,),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-13))
        np.save(f'weights/cross_{i}_{j}.npy',r.x)
        print(i,j,r.nit,r.fun,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:list(pool.map(refit,[(i,j) for i in range(41,46) for j in range(41,46) if i!=j and 43 in (i,j)]))
