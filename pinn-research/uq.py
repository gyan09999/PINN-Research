#%% Bayesian error bands for the Sod tube
# This notebook contains the three entropy PINN checkpoints from the prior experiment. Run all cells in order. No GPU or downloads needed. We freeze the networks and learn a Bayesian model of their prediction errors. This does not infer a posterior over network weights. Early exact solutions are required for calibration. The later profiles are reserved for evaluation.
#%%
import numpy as np, matplotlib.pyplot as plt, io, base64, csv
from scipy.special import expit
from scipy.stats import t as student, spearmanr
from threadpoolctl import threadpool_limits
g=1.4
encoded = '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'
with np.load(io.BytesIO(base64.b64decode(encoded))) as data:
    W = np.array([data[k] for k in sorted(data.files)])
assert W.shape==(3,747)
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
#%% 2  |  Freeze the networks and compute warning signals
# The centre is the mean of three fixed entropy models. Their sample standard deviation measures disagreement. Local variation is the absolute spatial derivative of their mean multiplied by 0.01, a fixed dimensionless distance. It can flag shared smoothing even when all networks agree. Neither signal needs the exact solution.
#%%
x = (np.arange(800)+.5)/800
fields = ['Density','Velocity','Pressure']
def evaluate(time):
    X=np.column_stack([x,np.full_like(x,time)])
    with threadpool_limits(limits=1):
        values=np.array([forward(w,X)[0].T for w in W])
    mean=values.mean(0)
    spread=values.std(0,ddof=1)
    change=.01*abs(np.gradient(mean,x,axis=1))
    return mean,spread,change,exact(x,time)
cal_times=[.05,.075,.10,.125]
test_times=[.15,.175,.20]
cal=np.stack([evaluate(time) for time in cal_times],axis=-1)
#%% 3  |  Bayesian calibration
# For each field, split the disagreement and variation into three levels each using calibration terciles. Within each of nine groups, approximate the signed error as a zero-mean normal with unknown variance v. The prior is inverse-gamma with shape 2 and scale 0.0001 (prior RMS scale 0.01). For n errors e the posterior has shape a = 2 + n/2 and scale b = 0.0001 + sum(e²)/2. The predictive error is Student t with 2a degrees of freedom and scale sqrt(b/a). Tails extend beyond physical bounds. These are marginal error bands, not simultaneous confidence bands.
#
# The grid points are correlated. Treating them as independent is a working approximation that can overstate precision. The constant and disagreement-only versions isolate what each signal adds.
#%%
def fit(j,mode):
    m,d,c,truth=cal[:,j]
    edges=[np.quantile(v,[1/3,2/3]) for v in (d,c)]
    def group(sd,variation):
        z=np.zeros_like(sd,dtype=int)
        if mode!='constant': z+=np.searchsorted(edges[0],sd)
        if mode=='both': z+=3*np.searchsorted(edges[1],variation)
        return z
    idx=group(d,c).ravel()
    a0=2+np.bincount(idx,minlength=9)/2
    b0=.0001+np.bincount(idx,weights=((truth-m)**2).ravel(),minlength=9)/2
    def band(sd,variation,level=.95):
        k=group(sd,variation)
        return (student.ppf((1+level)/2,2*a0)*np.sqrt(b0/a0))[k]
    return band
modes=['constant','spread','both']
fits={(j,mode):fit(j,mode) for j in range(3) for mode in modes}
#%% 4  |  Test on later times
# Coverage counts grid values inside the nominal 95% interval. Lower interval score is better. It charges full width plus 40 times any distance outside the band. For warning quality, select the widest 10% of bands and compute the fraction of the largest 10% of errors they cover. Ties at the selection threshold are weighted proportionally. A constant width scores 10% by construction.
#%%
def recall(width,err):
    threshold=np.sort(width)[-80]
    high=width>threshold
    tie=width==threshold
    selected=high+tie*((80-high.sum())/tie.sum())
    return selected[np.argsort(err)[-80:]].mean()
rows=[]
profiles=[]
for time in test_times:
    m,d,c,truth=evaluate(time)
    for j,field in enumerate(fields):
        err=abs(truth[j]-m[j])
        for mode in modes:
            half=fits[j,mode](d[j],c[j])
            outside=np.maximum(err-half,0)
            rows.append([time,field,mode,err.mean(),np.mean(err<=half),2*half.mean(),
                         np.mean(2*half+40*outside),recall(half,err)])
        profiles.extend(zip([time]*len(x),[field]*len(x),x,truth[j],m[j],d[j],m[j]-half,m[j]+half))
        if time==.20:
            assert np.isclose(err.mean(),np.mean(abs(m[j]-exact(x,time)[j])))
def save(name,header,records):
    with open(name,'w',newline='') as f:
        out=csv.writer(f)
        out.writerow(header.split())
        out.writerows(records)
save('Bayes_metrics.csv','time field mode MAE coverage95 mean_width interval_score top10_recall',rows)
save('Bayes_profiles.csv','time field x exact ensemble_mean spread lower95 upper95',profiles)
def average(mode,field=None):
    return np.mean([row[3:] for row in rows if row[2]==mode and field in [None,row[1]]],axis=0)
print('MAE, coverage, width, score, recall')
for mode in modes:
    print(mode,average(mode))
for field in fields:
    print(field,average('both',field))
print('Final time',*[r for r in rows if r[0]==.2 and r[2]=='both'])
#%% 5  |  Inspect the shock
# A diagnostic window extends 0.02 on either side of the exact shock. Its location is used only for evaluation. Pooled coverage can look good while the shock itself is poorly covered.
#%%
fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
fig.subplots_adjust(top=.85,hspace=.33,left=.10,right=.96)
fig.suptitle('Sod tube   /   Where do the error bands miss?',fontsize=17,y=.98)
shock=.5+S*.2
near=abs(x-shock)<=.02
for j,(ax,field) in enumerate(zip(axes,fields)):
    half=fits[j,'both'](d[j],c[j])
    miss=abs(m[j]-truth[j])>half
    print(field,'covered near shock',sum(~miss & near),'of',sum(near))
    ax.axvline(shock,ls=':',color='#7d818b')
    ax.fill_between(x,m[j]-half,m[j]+half,color='#b5e5dc',label='95% error band')
    ax.plot(x,m[j],color='#08766c',lw=2,label='PINN mean')
    ax.plot(x,truth[j],color='#192b46',lw=1.7,ls='--',label='Exact')
    ax.scatter(x[miss],truth[j,miss],color='#cc4321',s=9,label='Outside band',zorder=4)
    ax.set_title(f'{field}    /    {100*(~miss).mean():.1f}% covered',loc='left',fontsize=11)
    ax.set_xlim(0,1)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
axes[-1].set_xlabel('Position at t = 0.20')
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False)
plt.savefig('Bayes_bands.png',dpi=150)
plt.show()
