from train import forward
import sod,numpy as np,csv
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits
def reference(case,x,t):
    z=(x-.5)/t
    if case=='Euler':return sod.exact(x,t),sod.S
    if case=='Burgers':return (z<.5)[None,:].astype(float),.5
    if case=='Buckley':
        s=1/np.sqrt(2)
        speed=s/(s*s+(1-s)**2)
        v=np.where(z<=0,1.,0.)
        for i in np.where((z>0)&(z<speed))[0]:
            v[i]=brentq(lambda u:2*u*(1-u)/(u*u+(1-u)**2)**2-z[i],s,1.)
        return v[None,:],speed
    a=np.sqrt(2)
    h=brentq(lambda h:2*(a-np.sqrt(h))-(h-1)*np.sqrt(.5*(1+1/h)),1,2)
    v=2*(a-np.sqrt(h)); speed=h*v/(h-1)
    u=np.clip(2*(z+a)/3,0,v)
    return np.array([np.where(z>speed,1,(a-u/2)**2),np.where(z>speed,0,u)]),speed
names={'Euler':['density','velocity','pressure'],'Burgers':['u'],'Buckley':['saturation'],'Water':['depth','velocity']}
def predict(case,k,x,t):
    X=np.c_[x,np.full_like(x,t)]
    with np.load('Entropy_weights.npz') as saved:
        return np.stack([(sod.forward(saved[f'seed{s}_weight{k}'],X) if case=='Euler' else forward(np.load(f'{case}_{s}_{k}.npy'),X,len(names[case])))[0].T for s in (17,18,19)])
def main():
    rows=[]; profiles=[]
    x=(np.arange(800)+.5)/800
    for case,fields in names.items():
        for t in [.1,.15,.2]:
            truth,speed=reference(case,x,t)
            near=abs(x-.5-speed*t)<=.02
            for k in [0,1]:
                pred=predict(case,k,x,t)
                for j,field in enumerate(fields):
                    y=pred[:,j]; e=y-truth[j]; mean=e.mean(0); sd=e.std(0,ddof=1)
                    assert np.allclose(np.mean(e**2,axis=0),mean**2+2*sd**2/3)
                    for region,mask in [('all',np.ones_like(near)),('shock',near),('outside',~near)]:
                        d=mean[mask]; s=sd[mask]; err=e[:,mask]
                        same=(np.all(err>0,0)|np.all(err<0,0))
                        r=np.sqrt(np.mean(d*d)); spread=np.sqrt(np.mean(s*s))
                        rows.append([case,field,t,k,region,len(d),abs(d).mean(),r,spread,r/spread,np.median(abs(d)/(s+1e-8)),same.mean(),np.mean(d*d)/np.mean(err**2),np.corrcoef(err)[np.triu_indices(3,1)].mean(),y[:,mask].min(),y[:,mask].max()])
                    if t==.2:profiles.extend(zip([case]*800,[field]*800,[k]*800,x,truth[j],*y,mean,sd,near))
    for fname,h,data in [('diagnostics','case field time penalty region n MAE RMSE RMS_spread error_over_spread median_BSR same_sign_fraction common_MSE_fraction mean_pairwise_correlation min_pred max_pred',rows),('profiles','case field penalty x reference seed17 seed18 seed19 signed_mean_error spread shock',profiles)]:
        with open(fname+'.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow(h.split());w.writerows(data)
    for row in rows:
        if row[2]==.2 and row[4]!='outside':print(*row[:2],row[3],row[4],np.round(row[6:],4))
if __name__=='__main__':
    with threadpool_limits(1):main()
