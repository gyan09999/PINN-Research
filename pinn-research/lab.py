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
