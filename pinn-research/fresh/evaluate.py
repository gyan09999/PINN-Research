from model import *
from reference import reference
import csv
from pathlib import Path
def save(path,rows):
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]))
  w.writeheader()
  w.writerows(rows)
rows=[];cases=[]
x=(np.arange(800)+.5)/800
with threadpool_limits(1):
 for j in range(4):
  rng=np.random.default_rng([2026121807,j])
  params=np.c_[rng.uniform(.4,.56,400),rng.uniform(*limits[j],400)]
  seen=set(tuple(q) for split in ['train','test','cal'] for q in bank(j,split))
  for seed,n in [(914872,200),(785412,80)]:
   g=np.random.default_rng(seed)
   seen.update(zip(g.uniform(.4,.56,n),g.uniform(*limits[j],n)))
  assert len(set(map(tuple,params)))==400 and not seen.intersection(map(tuple,params))
  X=[];T=[]
  for index,(p,L) in enumerate(params):
   t,s=reference(j,x,p,L)
   i=np.where(abs(x-p-.2*s)<=.02)[0]
   assert len(i)==32 and i[0]>=32 and i[-1]+32<800
   xx=x[i[0]-32:i[-1]+33]
   X.append(inputs(j,xx,xx*0+.2,p,L+xx*0))
   T.append(t[i])
   cases.append(dict(family=families[j],index=index,split='selection' if index<100 else 'test',position=p,left=L))
  X=np.vstack(X); T=np.array(T)
  for start in range(18001,18031,5):
   for k in [0,1]:
    Y=np.array([forward(np.load(f'weights/{j}_{s}_{k}.npy'),X,j)[0].reshape(400,96,-1) for s in range(start,start+5)])
    assert np.isfinite(Y).all()
    for l,f in enumerate(fields[j]):
     y=Y[:,:,32:64,l]; mu=y.mean(0); t=T[:,:,l]
     def share(z):
      ss=((z-z.mean(0))**2).sum((1,2))
      return ss/ss.sum()
     a=share(y[:,:100]); b=share(y[:,100:])
     h=a.argmax(); peers=(5*mu-y)/4
     peer=peers[h]
     d=np.argmin([np.mean((Y[h,:100,r:r+32,l]-peer[:100])**2) for r in range(65)])
     shifted=Y[h,:,d:d+32,l]
     def e(v):return np.sqrt(np.mean((v[100:]-t[100:])**2))
     base=e(mu); errs=np.array([e(v) for v in peers])
     delta=100*(errs/base-1)
     gain=100*(1-np.mean((shifted[100:]-peer[100:])**2)/np.mean((y[h,100:]-peer[100:])**2))
     drop=100*(1-np.delete(y[:,100:],h,axis=0).var(0,ddof=1).mean()/y[:,100:].var(0,ddof=1).mean())
     assert np.isclose(drop,100*(1-4/3*(1-5*b[h]/4)))
     assert np.allclose(peer,np.delete(y,h,axis=0).mean(0))
     rows.append(dict(family=families[j],field=f,first_seed=start,entropy=k,selected=start+h,remains_leader=int(b.argmax()==h),test_share=100*b[h],variance_drop=drop,full_rmse=base,deleted_rmse=errs[h],deletion_pct=delta[h],random_pct=delta.mean(),excess_pct=delta[h]-delta.mean(),shift=d-32,disagreement_gain=gain,alignment_pct=100*(e(peer+(shifted-peer)/5)/base-1),**{f'delete_{n}_pct':v for n,v in enumerate(delta)}))
assert len(rows)==84
save('cases.csv',cases);save('runs.csv',rows)
summary=[]
for j in range(4):
 for f in fields[j]:
  for k in [0,1]:
   group=[r for r in rows if r['family']==families[j] and r['field']==f and r['entropy']==k]
   assert len(group)==6
   def col(name):return np.array([r[name] for r in group])
   summary.append(dict(family=families[j],field=f,entropy=k,stable=sum(col('remains_leader')),delete_hurts=sum(col('deletion_pct')>0),above_random=sum(col('excess_pct')>0),align_hurts=sum(col('alignment_pct')>0),gain_and_harm=sum((col('alignment_pct')>0)&(col('disagreement_gain')>0)),**{name:np.mean(col(name)) for name in ['full_rmse','variance_drop','deletion_pct','random_pct','excess_pct','disagreement_gain','alignment_pct']}))
save('summary.csv',summary)
