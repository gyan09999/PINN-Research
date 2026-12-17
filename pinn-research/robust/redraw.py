from experiment import *
def run_redraw():
    rows=[]
    for j in range(4):
        Y,T,M,_=gen(j,41)
        cells=np.random.default_rng([29341,j]).integers(800,size=(500,300))
        for l,f in enumerate(fields[j]):
            t=T[:,:,l];cov=[]
            for omit in range(-1,5):
                y=Y[:,:,:,l] if omit<0 else np.delete(Y[:,:,:,l],omit,axis=1)
                med=np.median(y,axis=1)
                mad=1.4826*np.median(abs(y-med[:,None,:]),axis=1)
                out=[]
                for c,s in [(y.mean(1),y.std(1,ddof=1)+1e-6),(med,lookup(med,mad,t[:100]))]:
                    scores=abs(t-c)/s
                    cal=scores[100:400][np.arange(300),cells]
                    q=np.partition(cal,285,axis=1)[:,285]
                    ts=np.sort(scores[400:][M])
                    out.append(np.searchsorted(ts,q,side='right')/len(ts))
                cov.append(out)
            cov=np.array(cov)
            a,b=abs(cov[1:]-cov[:1]).max(0)
            rows.append([families[j],f,np.median(a),np.median(b),np.mean(b<a),*np.quantile(b-a,[.05,.95])])
    write('redraws','family field median_A median_D fraction_D_smaller q05_change q95_change',rows)
if __name__=='__main__':
    with threadpool_limits(1):run_redraw()
