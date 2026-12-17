from score import *
import matplotlib.pyplot as plt
with open('influence.csv') as f:r=[v for v in csv.DictReader(f) if v['sample']=='original' and v['first_seed']=='41']
for v in r:
    a=np.sort([abs(float(v[t+'_pp'])) for t in ('spread','multiplier','centre')])
    if a[-1]-a[-2]<1e-9:print('tie',v['field'],v['omitted'],a)
with threadpool_limits(1):e,z,y=generate(0,1,'test')
fig,ax=plt.subplots(figsize=(8.4,4.8))
fig.subplots_adjust(top=.78,left=.11,bottom=.16,right=.95)
fig.text(.05,.915,'One model displaced the saturation front',weight='bold',fontsize=16,color='#19364c')
fig.text(.05,.85,'Buckley–Leverett    /    Entropy penalty on    /    100 test problems aligned at the exact front',color='#416371')
xx=np.linspace(-.075,.102,500)
def aligned(y):return np.array([np.interp(xx,z[i],v) for i,v in enumerate(y)]).mean(0)
ax.axvspan(-.02,.02,color='#dcefed')
for i in (0,1,3,4):ax.plot(xx,aligned(y[i,:,:,0]),color='#057a75',alpha=.8,lw=1.7,label='Other four runs' if i==0 else None)
ax.plot(xx,aligned(y[2,:,:,0]),color='#c34a22',lw=2.4,label='Seed 43')
ax.plot(xx,aligned((y-e)[0,:,:,0]),'--',color='#143247',label='Reference')
ax.text(0,.88,'Scored region',ha='center',fontsize=9,color='#057a75')
ax.set(xlabel='Position relative to the exact front',ylabel='Mean saturation',xlim=(xx.min(),xx.max()),ylim=(-.07,.97))
ax.legend(frameon=False,loc='upper right')
ax.spines[['right','top']].set_visible(False)
plt.savefig('Front_shift.png',dpi=175)
