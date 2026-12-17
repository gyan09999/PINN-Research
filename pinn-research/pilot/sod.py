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
dims = [2,24,24,3]
shapes = [(i+1,j) for i,j in zip(dims,dims[1:])]
cuts = np.cumsum([i*j for i,j in shapes])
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
from scipy.special import expit
