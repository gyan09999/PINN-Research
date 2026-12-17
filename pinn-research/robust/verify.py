from experiment import *
from estimator import fit,apply
os.makedirs('fitted',exist_ok=True)
results=list(csv.DictReader(open('results.csv')))
assert len(results)==216
with threadpool_limits(1):
 for j,s in [(0,41),(1,41),(2,41),(3,41),(0,101),(0,106)]:
    Y,T,M,P=gen(j,s)
    cells=np.random.default_rng([8611,j]).integers(800,size=300)
    for l,f in enumerate(fields[j]):
        y,t=Y[:,:,:,l],T[:,:,l]
        state=fit(y[:100],t[:100],y[100:400],t[100:400],cells)
        filename=f'fitted/{families[j]}_{f}_{s}.npz'
        np.savez(filename,**state)
        with np.load(filename) as loaded:
            pred,lo,hi=apply(y[400:],loaded)
        truth=t[400:]
        cov=(lo<=truth)&(truth<=hi)
        vals=[cov[M].mean(),(hi-lo)[M].mean(),cov.mean(),(hi-lo).mean(),state['q']]
        rec=next(r for r in results if (r['family'],r['field'],r['first_seed'],r['method'],r['omitted'])==(families[j],f,str(s),'D','all'))
        assert np.allclose(vals,[float(rec[k]) for k in ['shock_cov','shock_width','grid_cov','grid_width','q']],atol=1e-10,rtol=1e-10)
        print(filename,'reproduced')
