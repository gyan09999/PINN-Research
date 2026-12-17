"""Paired control-volume PINNs. No reference profiles used in training."""
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import sys
def maps(y,case):
    u=y[:,0]
    if case=='Water':
        h,v=y.T
        one=np.ones_like(v)
        F=np.stack([h*v,h*v*v+h*h/2],1)
        J=np.stack([v,h,v*v+h,2*h*v],1).reshape(-1,2,2)
        U=np.stack([h,h*v],1)
        K=np.stack([one,0*v,v,h],1).reshape(-1,2,2)
        return U,F,K,J,.5*h*(v*v+h),h*v*(.5*v*v+h),np.stack([.5*v*v+h,h*v],1),np.stack([v*(.5*v*v+2*h),h*(1.5*v*v+h)],1)
    if case=='Burgers':
        f=.5*u*u; df=u; q=u**3/3
    else:
        D=u*u+(1-u)**2
        f=u*u/D; df=2*u*(1-u)/D**2
        q=u*f-.5*u-.25*np.log(D)
    return y,f[:,None],np.ones_like(y)[:,:,None],df[:,None,None],.5*u*u,q,y,(u*df)[:,None]
def forward(w,X,m):
    A=w[:48].reshape(3,16); B=w[48:].reshape(17,m)
    z=np.column_stack([(X-[.5,.1])*[5,6],np.ones(len(X))])
    H=np.tanh(z@A)
    G=np.column_stack([H,np.ones(len(H))])
    y=G@B
    if m==2:y[:,0]+=1.5
    return y,(z,H,G,B)
def setup(case):
    m=2 if case=='Water' else 1
    rng=np.random.default_rng(100)
    n=240
    a,b=rng.uniform([.012,.008],[.085,.045],(n,2)).T
    x,t=rng.uniform([a,b],[1-a,.2-b])
    z,p=np.polynomial.legendre.leggauss(3)
    p=p/2
    Z=np.tile(z,n)
    X,T,A,B=[np.repeat(w,3) for w in [x,t,a,b]]
    pts=np.column_stack([np.r_[X+A*Z,X+A*Z,X+A,X-A],np.r_[T+B,T-B,T+B*Z,T+B*Z]])
    ct=np.r_[p/b[:,None],-p/b[:,None],np.zeros((2*n,3))].flatten()*.5
    cx=np.roll(ct,6*n)*np.tile(np.repeat(b/a,3),4)
    bc=np.array([(j,0) for j in (np.arange(128)+.5)/128]+[(j,k) for j in [0,1] for k in np.linspace(0,.2,32)])
    target=(bc[:,:1]<.5).astype(float)
    if m==2:target=np.c_[1+target,np.zeros(len(bc))]
    design=np.vstack([pts,bc])
    def loss(w,k):
        out,(Z,H,G,B)=forward(w,design,m)
        y=out[:len(pts)]
        U,F,K,J,e,q,de,dq=maps(y,case)
        R=(ct[:,None]*U+cx[:,None]*F).reshape(4,n,3,m).sum((0,2))
        E=np.maximum(0,(ct*e+cx*q).reshape(4,n,3).sum((0,2)))
        D=out[len(pts):]-target
        L=(np.sum(R**2)+k*np.sum(E**2))/n+40*np.sum(D**2)/len(bc)
        rep=lambda d:np.tile(np.repeat(d,3,axis=0),(4,1))
        dy=np.einsum('ij,ijk->ik',rep(R),ct[:,None,None]*K+cx[:,None,None]*J)+k*rep(E[:,None])*(ct[:,None]*de+cx[:,None]*dq)
        d=np.vstack([2*dy/n,80*D/len(bc)])
        grad=np.r_[(Z.T@((d@B[:-1].T)*(1-H*H))).ravel(),(G.T@d).ravel()]
        return L,grad
    return m,loss
def fit(case,seed):
    m,loss=setup(case)
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.3,48+17*m)
    for k in [0,1]:
        d=rng.normal(size=len(w)); d/=np.linalg.norm(d)
        check=(loss(w+1e-6*d,k)[0]-loss(w-1e-6*d,k)[0])/2e-6
        assert np.isclose(check,d@loss(w,k)[1],rtol=1e-5,atol=1e-6)
        r=minimize(loss,w,args=(k,),jac=True,method='L-BFGS-B',options=dict(maxiter=450,ftol=1e-13))
        print(case,seed,k,r.nit,r.fun,flush=True)
        np.save(f'{case}_{seed}_{k}.npy',r.x)
if __name__=='__main__':
    with threadpool_limits(1):
        for seed in [17,18,19]:fit(sys.argv[1],seed)
