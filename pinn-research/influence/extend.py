from model import *
def run(seed):
    with threadpool_limits(1):
        w=np.load(f'weights/0_{seed}_1.npy')
        _,loss=setup(0)
        r=minimize(loss,w,args=(1,),jac=True,method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-13))
        print(seed,r.nit,loss(w,1)[0],r.fun,r.message,flush=True)
        np.save(f'weights/extra_{seed}.npy',r.x)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as p:list(p.map(run,range(41,46)))
