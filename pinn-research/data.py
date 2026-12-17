import sys
sys.path.insert(0,'robust')
from experiment import *
with threadpool_limits(1):
 saved=list(csv.DictReader(open('robust/results.csv')))
 for j in range(4):
    Y,T,M,P=gen(j,41)
    cell=np.random.default_rng([8611,j]).integers(0,800,300)
    for l,f in enumerate(fields[j]):
        t=T[:,:,l];out={'truth':t[400:],'mask':M,'params':P[400:],'pred':Y[400:,:,:,l]}
        for omit in range(-1,5):
            y=Y[:,:,:,l] if omit<0 else np.delete(Y[:,:,:,l],omit,axis=1)
            m=y.mean(1);sd=y.std(1,ddof=1);med=np.median(y,axis=1);mad=1.4826*np.median(abs(y-med[:,None,:]),axis=1)
            for code,(c,s) in zip('ABCD',[(m,sd+1e-6),(med,mad+1e-6),(m,lookup(m,sd,t[:100])),(med,lookup(med,mad,t[:100]))]):
                cal=(abs(c[100:400]-t[100:400])/s[100:400])[np.arange(300),cell]
                q=np.sort(cal)[285];err=abs(c[400:]-t[400:]);h=s[400:]*q
                a=metrics(err[M].reshape(200,32),h[M].reshape(200,32));b=metrics(err,h)
                ref=next(r for r in saved if r['family']==families[j] and r['field']==f and r['first_seed']=='41' and r['method']==code and r['omitted']==(str(41+omit) if omit>=0 else 'all'))
                assert np.allclose(np.r_[q,a.mean(0),b.mean(0)],[float(ref[k]) for k in list(ref)[5:14]],rtol=1e-10,atol=1e-12)
                out[code+str(omit+1)]=np.c_[a,b,np.full(200,q)]
                out[code+str(omit+1)+"region"]=np.stack([c[400:][M].reshape(200,32),h[M].reshape(200,32)])
                if omit==-1:out[code]=np.stack([c[400:],h])
        np.savez(f'atlas/{j}_{l}',**out)
        print(j,f,flush=True)
