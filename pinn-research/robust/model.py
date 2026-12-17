import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import os
families=['Buckley','Burgers','Water','Euler']
limits=[(.82,1.),(.65,1.15),(1.55,2.25),(.65,1.1)]
fields=[['saturation'],['u'],['depth','velocity'],['density','velocity','pressure']]
def bank(j,split):
    count,seed={'train':(64,43729),'cal':(80,81231),'test':(100,98462)}[split]
    rng=np.random.default_rng([seed,j])
    return np.column_stack([rng.uniform(.4,.56,count),rng.uniform(*limits[j],count)])
def maps(y,case):
    if case=='Euler':
        r,u,p=y.T
        z=np.zeros_like(r);o=z+1
        e=2.5*p+.5*r*u*u
        U=np.stack([r,r*u,e],1)
        F=np.stack([r*u,r*u*u+p,(e+p)*u],1)
        K=np.stack([o,z,z,u,r,z,.5*u*u,r*u,2.5*o],1).reshape(-1,3,3)
        J=np.stack([u,r,z,u*u,2*r*u,o,.5*u**3,3.5*p+1.5*r*u*u,3.5*u],1).reshape(-1,3,3)
        s=1.4*np.log(r)-np.log(p)
        return U,F,K,J,r*s,r*s*u,np.stack([s+1.4,z,-r/p],1),np.stack([(s+1.4)*u,r*s,-u*r/p],1)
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
def inputs(j,x,t,x0,L):
    return np.column_stack([5*(x-x0),7*(t-.1),(L-np.mean(limits[j]))*2,np.ones_like(x)])
def forward(w,Z,j):
    A=w[:64].reshape(4,16);B=w[64:].reshape(17,-1)
    H=np.tanh(Z@A)
    G=np.column_stack([H,np.ones(len(H))])
    y=G@B
    d=np.ones_like(y)
    if j==2:y[:,0]+=1.5
    if j==3:
        d[:,::2]=expit(y[:,::2])
        y[:,::2]=np.logaddexp(y[:,::2],0)+1e-6
    return y,(H,G,B,d)
def setup(j):
    m=len(fields[j]);case=families[j]
    rng=np.random.default_rng(572+j)
    n=320
    params=bank(j,'train')
    loc,L=np.tile(params,(5,1)).T
    a,b=rng.uniform([.012,.008],[.085,.045],(n,2)).T
    x,t=rng.uniform([a,b],[1-a,.2-b])
    z,p=np.polynomial.legendre.leggauss(3)
    p=p/2
    Z=np.tile(z,n)
    X,T,A,B=[np.repeat(w,3) for w in [x,t,a,b]]
    pts=inputs(j,np.r_[X+A*Z,X+A*Z,X+A,X-A],np.r_[T+B,T-B,T+B*Z,T+B*Z],np.tile(np.repeat(loc,3),4),np.tile(np.repeat(L,3),4))
    ct=np.r_[p/b[:,None],-p/b[:,None],np.zeros((2*n,3))].flatten()*.5
    cx=np.roll(ct,6*n)*np.tile(np.repeat(b/a,3),4)
    loc,L=np.tile(params,(8,1)).T
    x=np.r_[rng.random(384),np.zeros(64),np.ones(64)]
    t=np.r_[np.zeros(384),rng.random(128)*.2]
    bc=inputs(j,x,t,loc,L)
    target=np.where(x<loc,L,0.)[:,None]
    if j==2:target=np.c_[np.where(x<loc,L,1),0*x]
    if j==3:target=np.c_[np.where(x<loc,1,.125),0*x,np.where(x<loc,L,.1)]
    design=np.vstack([pts,bc])
    def loss(w,k):
        out,(H,G,B,der)=forward(w,design,j)
        y=out[:len(pts)]
        U,F,K,J,e,q,de,dq=maps(y,case)
        R=(ct[:,None]*U+cx[:,None]*F).reshape(4,n,3,m).sum((0,2))
        E=np.maximum(0,(ct*e+cx*q).reshape(4,n,3).sum((0,2)))
        D=out[len(pts):]-target
        L=(np.sum(R**2)+k*np.sum(E**2))/n+40*np.sum(D**2)/len(bc)
        rep=lambda d:np.tile(np.repeat(d,3,axis=0),(4,1))
        dy=np.einsum('ij,ijk->ik',rep(R),ct[:,None,None]*K+cx[:,None,None]*J)+k*rep(E[:,None])*(ct[:,None]*de+cx[:,None]*dq)
        d=np.vstack([2*dy/n,80*D/len(bc)])*der
        return L,np.r_[(design.T@((d@B[:-1].T)*(1-H*H))).ravel(),(G.T@d).ravel()]
    return m,loss
def fit(item):
    j,seed,k=item
    with threadpool_limits(1):
        m,loss=setup(j)
        rng=np.random.default_rng(seed)
        w=rng.normal(0,.3,64+17*m)
        d=rng.normal(size=len(w));d/=np.linalg.norm(d)
        check=(loss(w+1e-6*d,k)[0]-loss(w-1e-6*d,k)[0])/2e-6
        assert np.isclose(check,d@loss(w,k)[1],rtol=1e-5,atol=1e-6)
        r=minimize(loss,w,args=(k,),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-13))
        print(j,seed,k,r.nit,r.fun,r.message,flush=True)
        np.save(f'weights/{j}_{seed}_{k}.npy',r.x)
if __name__=='__main__':
    os.makedirs('weights',exist_ok=True)
    with ProcessPoolExecutor(6) as pool:list(pool.map(fit,[(j,s,k) for s in range(41,46) for j in [0,3,1,2] for k in [0,1]]))
