#%% 5  |  Train a physics-informed neural network
# The inputs are position and time. Two tanh layers predict density, speed and pressure. Softplus keeps density and pressure positive. Training sees the initial jump and endpoint states only, plus the Euler equations at interior points. No exact or finite-volume profiles enter the loss.
#
# We approximate the strong-form residual by centred differences on network outputs, then differentiate the discrete loss analytically with respect to the weights. This makes a small CPU experiment possible without a deep learning framework. The stencil is a numerical approximation and a smooth network cannot reproduce a true jump exactly.
#%%
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
rng = np.random.default_rng(17)
dims = [2,24,24,3]
shapes = [(i+1,j) for i,j in zip(dims,dims[1:])]
cuts = np.cumsum([i*j for i,j in shapes])
w0 = np.concatenate([np.vstack([rng.normal(size=(i-1,j))*np.sqrt(2/(i+j-1)),np.zeros(j)]).ravel() for i,j in shapes])
def layers(w):
    return [z.reshape(s) for z,s in zip(np.split(w,cuts[:-1]),shapes)]
def forward(w,X):
    y = (X-[.5,.1])*[4,5]
    cache = []
    for k,W in enumerate(layers(w)):
        B = np.column_stack([y,np.ones(len(y))])
        z = B @ W
        if k<2:
            y = np.tanh(z)
            derivative = 1-y*y
        else:
            y = z.copy()
            y[:,::2] = np.logaddexp(0,z[:,::2])+1e-6
            derivative = np.ones_like(z)
            derivative[:,::2] = expit(z[:,::2])
        cache.append((B,W,derivative))
    return y,cache
def backward(cache,d):
    grads = []
    for B,W,derivative in cache[::-1]:
        d = d*derivative
        grads.append((B.T@d).ravel())
        d = d@W[:-1].T
    return np.concatenate(grads[::-1])
#%% 6  |  Conservation residual
# U contains the conserved quantities. F contains the corresponding fluxes. The pullback computes the chain rule for each of these two maps. A directional derivative test below checks the gradient of the entire objective.
#%%
def state(y,flux=False):
    r,u,p = y.T
    e = p/(g-1)+.5*r*u*u
    if flux:
        return np.column_stack([r*u,r*u*u+p,(e+p)*u])
    return np.column_stack([r,r*u,e])
def pullback(y,d,flux=False):
    r,u,p = y.T
    A,B,C = d.T
    if flux:
        return np.column_stack([A*u+B*u*u+.5*C*u**3,
             A*r+2*B*r*u+C*(g*p/(g-1)+1.5*r*u*u),B+C*g*u/(g-1)])
    return np.column_stack([A+B*u+.5*C*u*u,B*r+C*r*u,C/(g-1)])
h = .0001
points = rng.uniform([h,h],[1-h,.24-h],(1200,2))
def stencil(X):
    return np.vstack([X+[0,h],X-[0,h],X+[h,0],X-[h,0]])
def residual(parts):
    a1,a2,a3,a4 = parts
    return (state(a1)-state(a2)+state(a3,True)-state(a4,True))/(2*h)
xi = (np.arange(256)+.5)/256
tb = np.linspace(0,.24,64)
bc = np.vstack([np.column_stack([xi,0*xi]),np.column_stack([0*tb,tb]),np.column_stack([1+0*tb,tb])])
target = np.where(bc[:,0:1]<.5,[1.,0.,1.],[.125,0.,.1])
design = np.vstack([stencil(points),bc])
def objective(w):
    y,cache = forward(w,design)
    parts = np.split(y[:-len(bc)],4)
    R = residual(parts)
    D = y[-len(bc):]-target
    loss = (R**2).sum()/len(R)+100*(D**2).sum()/len(D)
    d = R/(h*len(R))
    grad = [pullback(part,(-1)**i*d,i>=2) for i,part in enumerate(parts)]
    return loss,backward(cache,np.vstack(grad+[200*D/len(D)]))
#%% 7  |  Optimisation
# L-BFGS uses a fixed set of interior samples. Run on CPU. The iteration budget is a stopping limit, not evidence of convergence.
#%%
history = []
with threadpool_limits(limits=1):
    direction = rng.normal(size=len(w0))
    direction /= np.linalg.norm(direction)
    step = 1e-5*direction
    numeric = (objective(w0+step)[0]-objective(w0-step)[0])/2e-5
    assert np.isclose(numeric,objective(w0)[1]@direction,rtol=1e-5,atol=1e-6)
    def record(w):
        value,gradient = objective(w)
        history.append(value)
        return value,gradient
    result = minimize(record,w0,jac=True,method='L-BFGS-B',
                      options=dict(maxiter=1500,ftol=1e-12,maxcor=25))
print(result.message, result.nit)
print('Initial and final objective',history[0],result.fun)
w = result.x
pred = forward(w,np.column_stack([x,T+0*x]))[0].T
print('PINN mean absolute errors',abs(pred-exact(x,T)).mean(axis=1))
#%% 8  |  Test against the exact solution
# Evaluate both methods at identical cell centres. Before waves reach the boundaries, mass and energy stay constant. Momentum increases by the pressure difference times elapsed time. We compare midpoint estimates against these exact integral targets.
#%%
import csv
ref = exact(x,T)
totals = np.array([.5625,.9*T,.55/(g-1)])
for name,values in [('PINN',pred),('Finite volume',q)]:
    print(name,'signed integral errors in mass, momentum, energy',
          state(values.T).mean(axis=0)-totals)
with open('Sod_profiles.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['x','t']+[m+'_'+v for m in ['exact','fv','pinn'] for v in ['density','velocity','pressure']])
    writer.writerows(np.vstack([x,T+0*x,ref,q,pred]).T)
fig,axes=plt.subplots(3,1,figsize=(9,7.6),sharex=True)
fig.subplots_adjust(top=.83,hspace=.22,left=.12,right=.96)
fig.suptitle(f'Sod shock tube   /   t = {T:.2f}',fontsize=18,y=.985)
for ax,label,truth,fv,nn in zip(axes,['Density','Velocity','Pressure'],ref,q,pred):
    ax.axvspan(.5-a*T,.5+tail*T,color='#e3f4ef')
    for speed in [V,S]:
        ax.axvline(.5+speed*T,color='#8190a0',ls=':')
    ax.plot(x,truth,color='#162745',lw=3,label='Exact')
    ax.plot(x,fv,'--',color='#009781',lw=2,label='Finite volume')
    ax.plot(x,nn,color='#d3441e',lw=1.9,label='PINN')
    ax.set_ylabel(label,fontsize=12)
    ax.set_xlim(0,1)
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
for speed,name in [((-a+tail)/2,'Expansion fan'),(V,'Contact'),(S,'Shock')]:
    axes[0].text(.5+speed*T,1.05,name,ha='center',transform=axes[0].get_xaxis_transform())
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.55),ncol=3,frameon=False)
axes[-1].set_xlabel('Position along the tube')
plt.savefig('Sod_PINN.png',dpi=150)
plt.show()
