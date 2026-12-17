from model import *
from reference import reference
import csv
x=(np.arange(800)+.5)/800
def generate(j,k,split):
    params=bank(j,split)
    X=np.vstack([inputs(j,x,x*0+.2,p,L+0*x) for p,L in params])
    y=np.stack([forward(np.load(f'weights/{j}_{s}_{k}.npy'),X,j)[0].reshape(len(params),800,-1) for s in range(41,46)])
    refs,s=zip(*(reference(j,x,p,L) for p,L in params))
    return y-np.stack(refs),x[None,:]-params[:,0:1]-.2*np.array(s)[:,None],y
def save(name,header,data):
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(data)
def run():
    details=[];summary=[];calibration=[];bounds=[]
    keys='rmse spread ratio same_sign coverage width interval_score'
    for j,fam in enumerate(families):
        rng=np.random.default_rng([8021,j])
        cells=rng.integers(0,800,80)
        idx=np.random.default_rng([2011,j]).integers(0,100,(5000,100))
        groups={}
        for k in [0,1]:
            ec,_,_=generate(j,k,'cal')
            e,z,y=generate(j,k,'test')
            assert np.isfinite(y).all()
            bounds.append([fam,k,y[:,:, :,0].min(),y[:,:,:,0].max(),np.mean((y[:,:,:,0]<0)|(y[:,:,:,0]>1)) if j==0 else ''])
            for m in [5,3]:
                sample=ec[:m,np.arange(80),cells,:]
                scores=abs(sample.mean(0))/(sample.std(0,ddof=1)+1e-6)
                q=np.sort(scores,axis=0)[76]
                for l,field in enumerate(fields[j]):
                    calibration.append([fam,field,k,m,q[l]])
                    err=e[:m,:,:,l]
                    d=err.mean(0);s=err.std(0,ddof=1)
                    half=(s+1e-6)*q[l]
                    same=((err>0).all(0)|(err<0).all(0))
                    for win in [.02,.01,.04,1.]:
                        mask=abs(z)<=win
                        avg=lambda a:np.sum(mask*a,axis=1)/mask.sum(1)
                        rms=np.sqrt(avg(d*d));spread=np.sqrt(avg(s*s))
                        assert spread.min()>0
                        measures=np.array([rms,spread,rms/spread,avg(same),avg(abs(d)<=half),avg(2*half),avg(2*half+40*np.maximum(abs(d)-half,0))]).T
                        groups[l,k,m,win]=measures
                        for i,r in enumerate(measures):details.append([fam,field,k,m,win,i,*r])
        for l,field in enumerate(fields[j]):
            for m in [5,3]:
                for win in [.02,.01,.04,1.]:
                    a,b=[groups[l,k,m,win] for k in [0,1]]
                    for col,key in enumerate(keys.split()):
                        aa,bb=a[:,col],b[:,col]
                        stat=np.median if key=='ratio' else np.mean
                        boot=stat(bb[idx],axis=1)-stat(aa[idx],axis=1)
                        row=[fam,field,m,win,key,stat(aa),stat(bb),stat(bb)-stat(aa),*np.quantile(boot,[.025,.975]),np.mean(bb<aa)]
                        summary.append(row)
                    if m==5 and win==.02:print(fam,field,np.round(a.mean(0),4),np.round(b.mean(0),4),np.round(summary[-7][8:10],4))
    save('summary','family field members radius metric off on change lower upper fraction_lower',summary)
    save('per_case','family field penalty members radius id '+keys,details)
    save('multipliers','family field penalty members multiplier',calibration)
    save('ranges','family penalty first_field_min first_field_max saturation_violation_rate',bounds)
if __name__=='__main__':
    with threadpool_limits(1):run()
