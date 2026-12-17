#%% Sod shock tube
# Run all cells in Colab. A partition at x = 0.5 separates two stationary gases. Removing it at t = 0 sends a shock to the right and an expansion fan to the left. All values are dimensionless. We solve the inviscid Euler equations with a constant heat capacity ratio of 1.4.
# 
# The initial (density, velocity, pressure) triples are (1, 0, 1) and (0.125, 0, 0.1). Keep the standard states fixed because the exact solution below assumes this wave pattern.
#%%
import numpy as np
import matplotlib.pyplot as plt
g = 1.4
T = 0.20  # Try 0.05 or 0.10, keeping 0 < T <= 0.24 before waves reach the ends
assert 0 < T <= .24
#%% 1  |  Exact reference
# Match the velocity behind the shock with the velocity at the end of the expansion fan. Bisection gives their common pressure. The wave speeds then split the tube into five regions. The exact reference is independent of the numerical grid.
#%%
a = np.sqrt(g)
b = (g-1)/(g+1)
def left_speed(p):
    return 2*a/(g-1)*(1-p**((g-1)/(2*g)))
def right_speed(p):
    return (p-.1)*np.sqrt(2/((g+1)*.125*(p+.1*b)))
lo, hi = .1, 1.
for _ in range(60):
    P = (lo+hi)/2
    if left_speed(P)>right_speed(P):
        lo = P
    else:
        hi = P
V = left_speed(P)
S = np.sqrt(((g+1)*P+(g-1)*.1)/(2*.125))
tail = V-a*P**((g-1)/(2*g))
def exact(x,t):
    z = (x-.5)/t
    u = np.clip(2*(a+z)/(g+1),0,V)
    c = 1-(g-1)*u/(2*a)
    rho = c**(2/(g-1))
    p = c**(2*g/(g-1))
    rho = np.where(z>V,.125*(P/.1+b)/(b*P/.1+1),rho)
    return np.where(z>S,np.array([[.125],[0],[.1]]),np.array([rho,u,p]))
print('Fan edges, contact and shock positions', .5+T*np.array([-a,tail,V,S]))
print('Common pressure and velocity', P,V)
#%% 2  |  Finite-volume simulation
# Each cell stores mass, momentum and total energy per unit volume. Shared interface fluxes transfer these quantities between neighbours. The Rusanov flux adds numerical diffusion to keep the calculation stable. End cells are copied into ghost cells for open boundaries.
#%%
def primitive(U):
    r,m,e = U
    return np.array([r,m/r,(g-1)*(e-.5*m*m/r)])
def solve(n,t_end):
    dx = 1/n
    x = (np.arange(n)+.5)*dx
    U = np.array([np.where(x<.5,1.,.125),np.zeros(n),
                  np.where(x<.5,1.,.1)/(g-1)])
    initial = U.sum(axis=1)*dx
    transfer = np.zeros(3)
    t = 0.
    while t<t_end:
        W = np.pad(U,((0,0),(1,1)),mode='edge')
        r,u,p = primitive(W)
        assert r.min()>0 and p.min()>0
        F = np.array([W[1], W[1]*u+p, (W[2]+p)*u])
        speed = abs(u)+np.sqrt(g*p/r)
        dt = min(t_end-t,.8*dx/speed.max())
        s = np.maximum(speed[:-1],speed[1:])
        flux = .5*(F[:,1:]+F[:,:-1]-s*np.diff(W,axis=1))
        U -= dt/dx*np.diff(flux,axis=1)
        transfer += dt*(flux[:,0]-flux[:,-1])
        t += dt
    assert np.max(abs(U.sum(axis=1)*dx-initial-transfer))<1e-10
    return x,primitive(U)
#%% 3  |  Grid refinement
# Compare cell values with exact samples at the cell centres. Read each row as the mean absolute error in density, velocity and pressure. This is a useful baseline for a future PINN on the same test points.
#%%
for n in (100,200,400,800):
    x,q = solve(n,T)
    print(n, np.mean(abs(q-exact(x,T)),axis=1))
#%% 4  |  Read the waves
# At the contact, density changes while pressure and velocity stay continuous. At the shock all three jump. Notice how the numerical method rounds off the contact. Repeat with fewer cells to see why accuracy near jumps deserves separate attention in a PINN comparison.
#%%
fig, axes = plt.subplots(3,1,figsize=(9,7),sharex=True)
fig.subplots_adjust(top=.83,hspace=.14,left=.12,right=.96)
fig.suptitle(f'Sod shock tube   /   t = {T:.2f}',fontsize=18,y=.985)
for ax,y,ref,label in zip(axes,q,exact(x,T),['Density','Velocity','Pressure']):
    ax.axvspan(.5-a*T,.5+tail*T,color='#d9f2ec')
    for speed in [V,S]:
        ax.axvline(.5+speed*T,color='#8696aa',ls=':')
    ax.plot(x,ref,color='#142e48',lw=2.6,label='Exact')
    ax.plot(x,y,'--',color='#db5724',lw=2,label=f'Finite volume • {n} cells')
    ax.set_ylabel(label,fontsize=12)
    ax.set_xlim(0,1)
    ax.grid(axis='y',alpha=.22)
    ax.spines[['top','right']].set_visible(False)
for speed,name in [((-a+tail)/2,'Expansion fan'),(V,'Contact'),(S,'Shock')]:
    axes[0].text(.5+speed*T,1.04,name,ha='center',transform=axes[0].get_xaxis_transform())
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,1.52),ncol=2,frameon=False)
axes[-1].set_xlabel('Position along the tube')
plt.savefig('Sod.png',dpi=150)
plt.show()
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
