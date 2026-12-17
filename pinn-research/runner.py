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
#%% 2  |  Train a physics-informed neural network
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
#%% 3  |  Conservation residual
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
#%% 4  |  Physical entropy inequality
# Use dimensionless specific entropy s = log(p) − γ log(ρ). The entropy density is ρs and its flux is ρus. Penalise only negative values of their time and space derivative sum. The squared negative part is differentiable at zero. Positive production is allowed. This is a soft, pointwise approximation, not a guarantee of weak entropy admissibility.
#%%
def entropy(y,flux=False):
    r,u,p = y.T
    s = np.log(p)-g*np.log(r)
    if flux:
        return r*u*s,np.column_stack([u*(s-g),r*s,u*r/p])
    return r*s,np.column_stack([s-g,np.zeros_like(r),r/p])
def production(parts):
    pairs = [entropy(z,i>=2) for i,z in enumerate(parts)]
    return sum((-1)**i*pair[0] for i,pair in enumerate(pairs))/(2*h),[pair[1] for pair in pairs]
def objective(w,weight):
    y,cache = forward(w,design)
    parts = np.split(y[:-len(bc)],4)
    R = residual(parts)
    D = y[-len(bc):]-target
    sigma,jac = production(parts)
    neg = np.minimum(sigma,0)
    loss = (R**2).sum()/len(R)+100*(D**2).sum()/len(D)+weight*np.mean(neg**2)
    grad = [(pullback(z,R,i>=2)+weight*neg[:,None]*jac[i])*
            ((-1)**i/(h*len(R))) for i,z in enumerate(parts)]
    return loss,backward(cache,np.vstack(grad+[200*D/len(D)]))
#%% 5  |  Matched training
# Both models use identical points, starts, optimiser settings and 1,500 iterations. Only the entropy weight changes. Three starts assess variability. On a CPU this cell can take several minutes.
#%%
def train(seed,weight):
    random = np.random.default_rng(seed)
    start = np.concatenate([np.vstack([random.normal(size=(i-1,j))*np.sqrt(2/(i+j-1)),np.zeros(j)]).ravel() for i,j in shapes])
    direction = random.normal(size=len(start))
    direction /= np.linalg.norm(direction)
    step = 1e-5*direction
    numeric = (objective(start+step,weight)[0]-objective(start-step,weight)[0])/2e-5
    assert np.isclose(numeric,objective(start,weight)[1]@direction,rtol=1e-5,atol=1e-6)
    result = minimize(objective,start,args=(weight,),jac=True,method='L-BFGS-B',
                      options=dict(maxiter=1500,ftol=1e-12,maxcor=25))
    print(seed,weight,result.nit,result.message)
    return result.x
seeds = [17,18,19]
weights = [0,1]
import sys
s=int(sys.argv[1])
with threadpool_limits(limits=1):
    for k in weights:
        np.save(f'm{s}_{k}',train(s,k))
