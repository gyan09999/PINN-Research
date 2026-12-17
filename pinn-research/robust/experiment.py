from model import *
from reference import reference
import csv
x=(np.arange(800)+.5)/800
def gen(j,start):
    params=[]
    for n,key in [(100,46112),(300,46113),(200,46114)]:
        rng=np.random.default_rng([key,j])
        params.extend(zip(rng.uniform(.4,.56,n),rng.uniform(*limits[j],n)))
    assert len(set(params))==600 and not set(params).intersection({tuple(p) for split in ['train','cal','test'] for p in bank(j,split)})
    y=[];refs=[];mask=[]
    weights=[np.load(f'weights/{j}_{i}_1.npy') for i in range(start,start+5)]
    for loc,L in params:
        X=inputs(j,x,x*0+.2,loc,L+0*x)
        y.append([forward(w,X,j)[0] for w in weights])
        ref,s=reference(j,x,loc,L)
        refs.append(ref);mask.append(abs(x-loc-.2*s)<=.02)
    assert np.all(np.sum(mask,axis=1)==32)
    return np.array(y),np.array(refs),np.array(mask)[400:],np.array(params)
def lookup(c,s,ref):
    # Only the first 100 reference solutions enter scale estimation.
    assert ref.shape==(100,800)
    ind=np.arange(800)
    change=abs(c[:,np.minimum(799,ind+16)]-c[:,np.maximum(0,ind-16)])
    v=np.searchsorted(np.quantile(change[:100],[.5,.75,.875,.9375,.96875,.984375]),change)
    w=np.searchsorted(np.quantile(s[:100],[1/3,2/3]),s)
    idx=3*v+w
    err=abs(c[:100]-ref)
    values=[]
    for i in range(21):
        a=err[idx[:100]==i]
        if len(a)<80:a=err[v[:100]==i//3]
        values.append(np.quantile(a if len(a) else err,.95))
    return np.maximum(1e-6,np.array(values)[idx])
def metrics(err,h):
    return np.stack([np.sqrt((err**2).mean(1)),(err<=h).mean(1),2*h.mean(1),(2*h+40*np.maximum(err-h,0)).mean(1)],axis=1)
def write(name,keys,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(keys.split());w.writerows(rows)
def run():
    rows=[];test=[];boot=[];case=[];stability=[]
    for j,start in [(0,41),(1,41),(2,41),(3,41),(0,101),(0,106)]:
        Y,T,mask,params=gen(j,start)
        if start==41:case.extend([[families[j],i,*v] for i,v in enumerate(params)])
        cell=np.random.default_rng([8611,j]).integers(0,800,300)
        ii=np.random.default_rng([463,j]).integers(0,200,(2000,200))
        for l,field in enumerate(fields[j]):
            head=[families[j],field,start]
            t=T[:,:,l]
            for omit in [-1,0,1,2,3,4]:
                y=Y[:,:,:,l] if omit<0 else np.delete(Y[:,:,:,l],omit,axis=1)
                m=y.mean(1);sd=y.std(1,ddof=1)
                med=np.median(y,axis=1);mad=1.4826*np.median(abs(y-med[:,None,:]),axis=1)
                cand=[(m,sd+1e-6),(med,mad+1e-6),(m,lookup(m,sd,t[:100])),(med,lookup(med,mad,t[:100]))]
                for code,(c,s) in zip('ABCD',cand):
                    tag=head+[start+omit if omit>=0 else 'all',code]
                    cal=(abs(c[100:400]-t[100:400])/s[100:400])[np.arange(300),cell]
                    q=np.sort(cal)[285]
                    err=abs(c[400:]-t[400:])
                    h=s[400:]*q
                    assert np.isfinite(h).all() and h.min()>0
                    local=err[mask].reshape(200,32);half=h[mask].reshape(200,32)
                    if code=='A':target=half.mean()
                    a=metrics(local,half)
                    b=metrics(err,h)
                    eq=metrics(local,half*target/half.mean())
                    rows.append(tag+[q,*a.mean(0),*b.mean(0),eq[:,1].mean(),eq[:,3].mean()])
                    if omit==-1:
                        test.extend([tag+[i,*u,*v] for i,(u,v) in enumerate(zip(a,b))])
                        if code=='A':base=a
                        else:
                            for k,key in enumerate(['rmse','coverage','width','score']):
                                delta=a[:,k]-base[:,k]
                                boot.append(tag+[key,delta.mean(),*np.quantile(delta[ii].mean(1),[.025,.975])])
                        print(*tag,np.round(a.mean(0),4),round(b[:,1].mean(),4),round(eq[:,1].mean(),4),flush=True)
            for code in 'ABCD':
                records=[r for r in rows if r[:3]==head and r[4]==code]
                r=records[0];d=max(records[1:],key=lambda z:abs(z[7]-r[7]))
                stability.append(head+[code,r[7],d[3],d[7],abs(r[7]-d[7])])
    f='family field first_seed omitted method '
    keys='shock_rmse shock_cov shock_width shock_score grid_rmse grid_cov grid_width grid_score'
    write('results',f+'q '+keys+' matched_width_cov matched_width_score',rows)
    write('case_results',f+'test_index '+keys,test)
    write('bootstrap',f+'metric difference_vs_A lo hi',boot)
    write('stability','family field first_seed method full_coverage worst_omission coverage_after max_abs_change',stability)
    write('cases','family index position left',case)
if __name__=='__main__':
    with threadpool_limits(1):run()
