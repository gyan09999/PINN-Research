#%% 9  |  Fit the moving interfaces explicitly
# We assume the Sod wave ordering and self-similarity. Only the expansion fan needs a smooth network. Its input s runs from zero to one across the fan. Six fixed random tanh features feed three trainable outputs, anchored at the left state. The fan width, density behind the shock and shock speed are trainable too. We provide no exact intermediate states, locations or profile labels.
#
# Within the fan we enforce the primitive Euler equations in similarity coordinates and the left-going acoustic characteristic. The contact shares pressure and velocity by construction. Across the shock we enforce the three Rankine–Hugoniot balances. Bounds select the compressive branch for this benchmark. This is a specialised hybrid solver, with considerably more prior information than the baseline.
#%%
from scipy.optimize import least_squares
def fit_fan(seed):
    random = np.random.default_rng(seed)
    slope = random.uniform(.55,1.35,6)
    centre = np.linspace(0,1,6)+random.uniform(-.05,.05,6)
    def features(s):
        z = np.tanh((s[:,None]-centre)*slope)
        return z+np.tanh(centre*slope),slope*(1-z*z)
    H,J = features(np.linspace(0,1,81))
    def equations(w):
        width,density,speed = w[-3:]
        A = w[:-3].reshape(6,3)
        r,u,p = ([1,0,1]+H@A).T
        dr,du,dp = (J@A).T
        xi = -np.sqrt(g)+width*np.linspace(0,1,len(r))
        v = u-xi
        interior = np.array([v*dr+r*du,r*v*du+dp,v*dp+g*p*du,r*v*v-g*p])
        pair = np.array([[density,u[-1],p[-1]],[.125,0,.1]])
        jump = np.diff(state(pair,True)-speed*state(pair),axis=0)[0]
        return np.r_[interior.ravel()/np.sqrt(len(r)),jump]
    start = np.r_[np.linalg.lstsq(H,np.linspace(0,1,len(H))[:,None]*[-.5,.75,-.6],rcond=None)[0].ravel(),1.,.25,1.6]
    fit = least_squares(equations,start,jac='cs',bounds=(np.r_[np.full(18,-np.inf),.1,.126,1.06],np.r_[np.full(18,np.inf),2.,1.,3.]),gtol=1e-13,xtol=1e-13,ftol=1e-13,max_nfev=500)
    width,density,speed = fit.x[-3:]
    A = fit.x[:-3].reshape(6,3)
    contact = (H[-1]@A)[1]
    assert -np.sqrt(g)+width<contact<speed
    def predict(xx,t):
        xi = (xx-.5)/t
        s = np.clip((xi+np.sqrt(g))/width,0,1)
        values = [1.,0.,1.]+features(s)[0]@A
        values[xi>contact,0] = density
        values[xi>speed] = [.125,0,.1]
        return values.T
    return predict,np.array([-np.sqrt(g),width-np.sqrt(g),contact,speed]),fit
#%% 10  |  Repeat with different features
# Compare five seeds on the same 800 points. Also report wave position errors separately because a grid can miss a small shift. Integrate each smooth segment separately by Gauss–Legendre quadrature so the integral check is insensitive to how a jump aligns with the grid.
#%%
def integral_error(model,edges,t):
    nodes,weights = np.polynomial.legendre.leggauss(32)
    bounds = np.r_[0,.5+t*edges,1]
    total = np.zeros(3)
    for l,r in zip(bounds,bounds[1:]):
        xx = (l+r)/2+(r-l)/2*nodes
        total += (r-l)/2*weights@state(model(xx,t).T)
    return total-np.array([.5625,.9*t,.55/(g-1)])
with threadpool_limits(limits=1):
    runs = [fit_fan(seed) for seed in range(5)]
for seed,(model,edges,fit) in enumerate(runs):
    print(seed,fit.success,fit.nfev,'MAE',abs(model(x,T)-ref).mean(axis=1),
          'contact/shock position error',T*abs(edges[2:]-[V,S]),
          'balance error',integral_error(model,edges,T))
#%% 11  |  Check errors between grid points
# Split the integration domain at both sets of jumps. This counts the narrow intervals where a displaced jump gives a large error. The three times below sample the same similarity profile and do not represent different initial conditions.
#%%
def continuous_error(model,edges,t):
    z,m = np.polynomial.legendre.leggauss(96)
    cuts = np.unique(np.r_[0,.5+t*np.r_[edges,-a,tail,V,S],1])
    err = np.zeros(3)
    for l,r in zip(cuts,cuts[1:]):
        xx = (l+r)/2+(r-l)*z/2
        err += (r-l)/2*(abs(model(xx,t)-exact(xx,t))@m)
    return err
def baseline(xx,t):
    return forward(w,np.column_stack([xx,xx*0+t]))[0].T
for t in [.05,.10,T]:
    errors = np.array([continuous_error(model,edges,t) for model,edges,_ in runs])
    print('Time',t,'integrated absolute error, median and worst by field',np.median(errors,axis=0),errors.max(axis=0))
    print('Baseline',continuous_error(baseline,[],t))
grid_errors = np.array([abs(model(x,T)-ref).mean(axis=1) for model,_,_ in runs])
print('Median grid errors',np.median(grid_errors,axis=0))
with open('Sod_hybrid_metrics.csv','w',newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['seed','time','density_MAE','velocity_MAE','pressure_MAE','contact_abs_error','shock_abs_error','mass_error','momentum_error','energy_error','density_L1','velocity_L1','pressure_L1'])
    for seed,(model,edges,_) in enumerate(runs):
        writer.writerow([seed,T,*grid_errors[seed],*abs(T*(edges[2:]-[V,S])),*integral_error(model,edges,T),*continuous_error(model,edges,T)])
#%% 12  |  Compare the shock region and errors
# The zoom uses seed zero, chosen by index. The bars use all five hybrid runs. A lower bar means a smaller mean absolute error. This comparison is specific to the standard Sod problem, where the wave pattern is known.
#%%
fig,(left,right)=plt.subplots(1,2,figsize=(10,4.7))
fig.subplots_adjust(top=.74,bottom=.15,wspace=.34,left=.08,right=.98)
fig.suptitle('Sod tube    /    Resolving the velocity jump',fontsize=16,y=.98)
xx=np.linspace(.5+T*S-.10,.5+T*S+.09,1500)
for vals,label,color,style in [(exact(xx,T),'Exact','#102441','-'),(baseline(xx,T),'Original PINN','#c34821','-'),(runs[0][0](xx,T),'Hybrid, seed 0','#009581','--')]:
    left.plot(xx,vals[1],style,color=color,lw=2.3,label=label)
left.set(xlabel='Position',ylabel='Velocity',title=f'Shock region at t = {T:.2f}')
left.legend(frameon=False,fontsize=9,loc='center left')
for i,(err,label,color) in enumerate([(abs(pred-ref).mean(axis=1),'Original PINN','#c34821'),(abs(q-ref).mean(axis=1),'Finite volume','#475881'),(np.median(grid_errors,axis=0),'Hybrid median','#009581')]):
    right.bar(np.arange(3)+.24*(i-1),err-1e-7,width=.22,bottom=1e-7,color=color,label=label)
right.set_yscale('log')
right.set_ylim(1e-7,.1)
right.set_xticks(range(3),['Density','Velocity','Pressure'])
right.set_title('Mean absolute error  /  log scale')
right.legend(frameon=False,ncol=3,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.11))
for ax in [left,right]:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
plt.savefig('Sod_hybrid.png',dpi=150)
plt.show()
