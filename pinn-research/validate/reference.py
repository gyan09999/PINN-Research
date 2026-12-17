import numpy as np
from scipy.optimize import brentq
def reference(j,x,x0,L,t=.2):
    z=(x-x0)/t
    if j==0:
        a=1/np.sqrt(2)
        s=a/(a*a+(1-a)**2)
        # Invert f'(u) on the upper branch using v=(2u-1)^2.
        r=np.clip(z,0,s)
        v=(2-r)/(np.sqrt(1+4*r)+1+r)
        u=np.minimum(L,(1+np.sqrt(v))/2)
        return np.where(z<s,u,0)[:,None],s
    if j==1:return np.where(z<L/2,L,0)[:,None],L/2
    if j==2:
        a=np.sqrt(L)
        h=brentq(lambda h:2*(a-np.sqrt(h))-(h-1)*np.sqrt(.5*(1+1/h)),1,L)
        v=2*(a-np.sqrt(h));s=h*v/(h-1)
        u=np.clip(2*(z+a)/3,0,v)
        return np.column_stack([np.where(z>s,1,(a-u/2)**2),np.where(z>s,0,u)]),s
    g=1.4;a=np.sqrt(g*L);b=(g-1)/(g+1)
    left=lambda p:2*a/(g-1)*(1-(p/L)**((g-1)/(2*g)))
    P=brentq(lambda p:left(p)-(p-.1)*np.sqrt(2/((g+1)*.125*(p+.1*b))),.1,L)
    V=left(P)
    s=np.sqrt(((g+1)*P+(g-1)*.1)/(.25))
    u=np.clip(2*(a+z)/(g+1),0,V)
    c=1-(g-1)*u/(2*a)
    rho=np.where(z>V,.125*(P/.1+b)/(b*P/.1+1),c**(2/(g-1)))
    return np.where((z>s)[:,None],[.125,0,.1],np.c_[rho,u,L*c**(2*g/(g-1))]),s
