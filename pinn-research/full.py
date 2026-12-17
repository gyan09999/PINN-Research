#%% Entropy-constrained PINN for the Sod shock tube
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
with threadpool_limits(limits=1):
    models = {(s,k):train(s,k) for s in seeds for k in weights}
#%% 6  |  Independent assessment
# The same 8,192 unseen points test the differential inequality for every model. We also test 1,024 unseen space-time rectangles, integrating entropy fluxes along all four faces with 12-point Gauss quadrature. The signed net outward flux divided by box area should be nonnegative. RMS below refers to the root mean square of the negative part only. The analytical solution enters only the field error calculation.
#%%
import csv
test_rng = np.random.default_rng(321)
test = test_rng.uniform([h,h],[1-h,.24-h],(8192,2))
centre = test_rng.uniform([.03,.015],[.97,.225],(1024,2))
dx,dt = test_rng.uniform([.005,.003],[.03,.015],centre.shape).T
nodes,quad = np.polynomial.legendre.leggauss(12)
def violations(w):
    parts = np.split(forward(w,stencil(test))[0],4)
    local = production(parts)[0]
    def face(axis,sign):
        pts = np.repeat(centre[:,None,:],len(nodes),axis=1)
        pts[:,:,axis] += sign*[dx,dt][axis][:,None]
        pts[:,:,1-axis] += [dt,dx][axis][:,None]*nodes
        y = forward(w,pts.reshape(-1,2))[0]
        return entropy(y,axis==0)[0].reshape(len(centre),-1)@(quad/2)
    box = (face(0,1)-face(0,-1))/(2*dx)+(face(1,1)-face(1,-1))/(2*dt)
    return [np.sqrt(np.mean(np.minimum(z,0)**2)) for z in (local,box)]
x = (np.arange(800)+.5)/800
def profile(w,t):
    return forward(w,np.column_stack([x,0*x+t]))[0].T
rows = []
with threadpool_limits(limits=1):
    for (seed,k),w in models.items():
        tests = violations(w)
        for t in [.05,.1,T]:
            pred = profile(w,t)
            err = abs(pred-exact(x,t)).mean(axis=1)
            balance = state(pred.T).mean(axis=0)-np.array([.5625,.9*t,.55/(g-1)])
            rows.append([seed,k,t,*tests,*err,*balance])
with open('Entropy_metrics.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow('seed weight time point_negative_rms box_negative_rms density_MAE velocity_MAE pressure_MAE mass_error momentum_error energy_error'.split())
    writer.writerows(rows)
r = np.array(rows)
print('Seed, weight, time, point RMS, box RMS, density, velocity, pressure MAE')
print(r[r[:,2]==T,:8])
stats = np.array([np.median(r[(r[:,1]==k)&(r[:,2]==T),3:8],axis=0) for k in weights])
print('Medians',stats)
#%% 7  |  Interpret the results
# Each dot represents one initialisation. The bars show medians. Lower is better on both panels. Entropy violations and profile errors measure different properties. Neither a finite collection of tests nor a penalty proves the inequality everywhere.
#%%
fig,axes = plt.subplots(1,2,figsize=(10,4.7))
fig.subplots_adjust(top=.73,bottom=.16,wspace=.30)
fig.suptitle('Sod tube   /   Does the entropy penalty help?',fontsize=16,y=.97)
for ax,start,labels,title in zip(axes,[0,2],[['Points','Boxes'],['Density','Velocity','Pressure']],['Negative entropy production • RMS',f'Mean absolute error at t = {T:.2f}']):
    for k,col,name in [(0,'#526680','Standard'),(1,'#008376','Entropy penalty')]:
        pos = np.arange(len(labels))+(k-.5)*.37
        ax.bar(pos,stats[k,start:start+len(labels)],width=.34,color=col,label=name)
        vals = r[(r[:,1]==k)&(r[:,2]==T),3+start:3+start+len(labels)]
        for j,line in enumerate(vals):
            ax.scatter(pos+.055*(j-1),line,s=24,facecolor='white',edgecolor='#152b44',zorder=3)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_title(title,fontsize=11,pad=12)
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.22)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
fig.text(.5,.03,'Bars show medians. Dots show the three training runs per model.',ha='center',fontsize=10)
plt.savefig('Entropy.png',dpi=150)
plt.show()
