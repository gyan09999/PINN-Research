from sensitivity import *
with threadpool_limits(1):
    rows=[]
    for seeds in [range(41,46),range(101,111)]:
        for k in [0,1]:
            cal,_=examples(k,seeds,'cal')
            test,mask=examples(k,seeds,'test')
            sc=abs(cal.mean(1))/(cal.std(1,ddof=1)+1e-6)
            ts=abs(test.mean(1))/(test.std(1,ddof=1)+1e-6)
            loc=np.random.default_rng(1591).integers(0,800,(1000,80))
            factors=np.sort(sc[np.arange(80),loc],axis=1)[:,76]
            cov=np.searchsorted(np.sort(ts[mask]),factors,side='right')/mask.sum()
            rows.append([len(seeds),k,*np.quantile(cov,[.05,.5,.95])])
    save('calibration_sensitivity','size penalty q05 median q95',rows)
