"""Run with Python 3 and NumPy, passing the restored pinn-original directory as argument."""
import csv,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
rows=[]
for key,name in zip(['0_0','1_0','2_0','2_1','3_0','3_1','3_2'],['Buckley saturation','Burgers u','Water depth','Water velocity','Euler density','Euler velocity','Euler pressure']):
    z=np.load(root/'atlas'/(key+'.npz'),allow_pickle=False)
    m=z['mask']
    assert m.shape==(200,800) and np.all(m.sum(1)==32)
    i,k=np.where(m)
    assert k.min()>=32 and k.max()+32<800
    pred=z['pred']; y=pred[i,:,k].reshape(200,32,5)
    truth=z['truth'][m].reshape(200,32)
    mu=y.mean(2)
    ss=((y-mu[:,:,None])**2).sum(axis=1)
    def share(a):return a.sum(0)/a.sum()
    a,b=share(ss[:100]),share(ss[100:])
    boot=np.random.default_rng(20261218+int(key[0])).integers(100,size=(5000,100))
    for j in range(5):
        peer=np.delete(y,j,axis=2).mean(2)
        assert np.allclose(peer,(5*mu-y[:,:,j])/4)
        gap=y[:,:,j]-peer
        offset=-gap[:100].mean()
        limit=int(sys.argv[2]) if len(sys.argv)>2 else 32
        assert k.min()>=limit and k.max()+limit<800
        shifts=np.arange(-limit,limit+1)
        errors=np.array([zpred[i,k+d].reshape(200,32)-peer for zpred in [pred[:,j,:]] for d in shifts])
        best=np.argmin((errors[:,:100]**2).mean((1,2)))
        aligned=errors[best]
        assert np.allclose(errors[limit],gap)
        def mse(v):return np.mean(v[100:]**2)
        def gain(v):return 100*(1-mse(v)/mse(gap))
        spread=y[100:].var(2,ddof=1).mean()
        reduced=np.delete(y[100:],j,axis=2).var(2,ddof=1).mean()
        assert np.isclose(reduced/spread,4/3*(1-5*b[j]/4))
        def case_mse(v):return (v[100:]**2).mean(1)[boot].mean(1)
        ci=np.percentile(100*(np.sqrt(case_mse(peer+aligned/5-truth)/case_mse(mu-truth))-1),[2.5,97.5])
        rows.append(dict(field=name,seed=j+41,selected=int(j==a.argmax()),fit_share_pct=100*a[j],test_share_pct=100*b[j],test_leader=int(j==b.argmax()),variance_drop_pct=100*(1-reduced/spread),sample_shift_cells=int(shifts[best]),offset=offset,shift_gain_pct=gain(aligned),offset_gain_pct=gain(gap+offset),full_rmse=mse(mu-truth)**.5,deleted_rmse=mse(peer-truth)**.5,aligned_rmse=mse(peer+aligned/5-truth)**.5,rmse_change_pct=100*((mse(peer+aligned/5-truth)/mse(mu-truth))**.5-1),low=ci[0],high=ci[1]))
with open(f'shift_results_{limit}.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    if r['selected']:print(*[round(x,5) if isinstance(x,float) else x for x in r.values()])
