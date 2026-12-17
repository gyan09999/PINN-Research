from analysis import *
import matplotlib.pyplot as plt
from train import maps
# Verify flux and entropy derivatives, jump speeds and saved Euler errors.
for case in ['Buckley','Burgers','Water']:
    y=np.array([[.26],[.83]]) if case!='Water' else np.array([[1.2,.25],[1.7,.1]])
    U,F,K,J,e,q,de,dq=maps(y,case)
    for i in range(y.shape[1]):
        d=np.zeros_like(y);d[:,i]=1e-6
        plus,minus=maps(y+d,case),maps(y-d,case)
        for z,v in zip([0,1,4,5],[K,J,de,dq]):
            assert np.allclose((plus[z]-minus[z])/2e-6,v[...,i],atol=1e-8)
    _,s=reference(case,np.array([0.]),.2)
    sides,_=reference(case,.5+.2*s+np.array([-1e-10,1e-10]),.2)
    U,F,*_=maps(sides.T,case)
    assert np.max(abs(np.diff(F-s*U,axis=0)))<1e-6
x=(np.arange(800)+.5)/800
with open('Entropy_metrics.csv') as f:
    for row in csv.DictReader(f):
        t=float(row['time'])
        y=predict('Euler',int(row['weight']),x,t)[int(row['seed'])-17]
        assert np.allclose(abs(y-sod.exact(x,t)).mean(1),[float(row[field+'_MAE']) for field in names['Euler']])
print('Derivative, shock balance and Euler reproduction checks passed.')
with open('diagnostics.csv') as f:
    rows=[r for r in csv.DictReader(f) if r['region']=='shock' and float(r['time'])==.2]
fig,ax=plt.subplots(figsize=(9,5.5))
fig.subplots_adjust(left=.29,right=.92,top=.74,bottom=.17)
labels=['Euler   /   Density','Euler   /   Velocity','Euler   /   Pressure','Burgers   /   u','Buckley–Leverett   /   S','Shallow water   /   Depth','Shallow water   /   Velocity']
for k,color,lab in [('0','#486487','No penalty'),('1','#008477','Entropy penalty')]:
    values=[float(r['error_over_spread']) for r in rows if r['penalty']==k]
    print(k,values)
    y=np.arange(7)+(.16 if k=='1' else -.16)
    ax.barh(y,values,height=.28,color=color,label=lab)
    for z,val in zip(y,values):ax.text(val+.2,z,f'{val:.2f}',va='center',size=9)
ax.set_yticks(range(7),labels);ax.invert_yaxis()
ax.set_xlim(0,23);ax.axvline(1,color='#35383b',ls=':',lw=1)
ax.spines[['top','right','left']].set_visible(False)
ax.set_xlabel('Ensemble mean RMSE divided by RMS ensemble spread')
fig.text(.055,.925,'Does entropy regularisation reduce shared error?',size=17,weight='bold')
fig.text(.055,.86,'Shock window at t = 0.20   •   Three models per group   •   Dotted line marks equal error and spread')
fig.legend(loc='upper center',bbox_to_anchor=(.55,.83),ncol=2,frameon=False)
fig.text(.055,.035,'A lower ratio can reflect greater disagreement, smaller errors, or both. This ratio does not measure coverage.',size=9)
plt.savefig('Shared_error.png',dpi=160)
