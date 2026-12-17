from score import *
from itertools import permutations,product
def data(j,k,start,n,split,extra):
    if split in ['cal','test']:params=bank(j,split)
    else:
        r=np.random.default_rng(914872 if split=='newtest' else 785412)
        N=200 if split=='newtest' else 80
        params=np.c_[r.uniform(.4,.56,N),r.uniform(*limits[j],N)]
    X=np.vstack([inputs(j,x,x*0+.2,p,L+0*x) for p,L in params])
    def weights(s):return np.load('weights/'+(f'extra_{s}' if extra else f'{j}_{s}_{k}')+'.npy')
    y=np.stack([forward(weights(s),X,j)[0].reshape(len(params),800,-1) for s in range(start,start+n)])
    refs,s=zip(*(reference(j,x,p,L) for p,L in params))
    return y-np.stack(refs),x[None,:]-params[:,0:1]-.2*np.array(s)[:,None],y,params
def stats(e,c):
    q=np.sort(abs(c.mean(0))/(c.std(0,ddof=1)+1e-6))[76]
    return e.mean(0),e.std(0,ddof=1)+1e-6,q
def rms(a):return np.sqrt((a*a).mean(-1)).mean()
def decompose(a,b):
    v={}
    for bits in product([0,1],repeat=3):
        d,s,q=[(a,b)[bit][i] for i,bit in enumerate(bits)]
        v[bits]=(abs(d)<=q*s).mean()
    phi=np.zeros(3)
    for order in permutations(range(3)):
        bits=[0,0,0]
        for i in order:
            prev=v[tuple(bits)];bits[i]=1
            phi[i]+=(v[tuple(bits)]-prev)/6
    assert abs(phi.sum()-v[1,1,1]+v[0,0,0])<1e-10
    return phi,v
rows=[];swaps=[];front=[];res=[]
def audit(j,k,start=41,n=5,new=False,extra=False):
    label=('fresh' if new else 'original')+('_extended' if extra else '')
    ec=data(j,k,start,n,'newcal' if new else 'cal',extra)[0]
    et,z,y,params=data(j,k,start,n,'newtest' if new else 'test',extra)
    cells=np.random.default_rng(74812 if new else [8021,j]).integers(0,800,80)
    mask=abs(z)<=.02
    for l,field in enumerate(fields[j]):
        c=ec[:,np.arange(80),cells,l]
        e=et[:,:,:,l][:,mask].reshape(n,len(z),32)
        full=stats(e,c)
        ss=((e-full[0])**2).sum()
        for i in range(n):
            seed=start+i
            ident=[families[j],field,k,start,n,label,seed]
            reduced=np.delete(e,i,0)
            alt=stats(reduced,np.delete(c,i,0))
            share=((e[i]-full[0])**2).sum()/ss
            assert np.isclose(((reduced-alt[0])**2).sum(),ss*(1-n/(n-1)*share))
            phi,v=decompose(full,alt)
            a=v[0,0,0];b=v[1,1,1]
            rows.append(ident+[rms(e[i]),share,rms(full[0]),rms(alt[0]),full[1].mean()-1e-6,alt[1].mean()-1e-6,full[2],alt[2],a,b,100*(b-a),*(100*phi),['centre','spread','multiplier'][np.argmax(abs(phi))]])
            if j==0 and k==1 and start==41:
                for bits,value in v.items():swaps.append(ident+list(bits)+[value])
                # rightmost downward crossing of half the reference jump
                prof=y[i,:,:,0];level=1/np.sqrt(8)
                matches=(prof[:,:-1]>=level)&(prof[:,1:]<level)
                pos=798-np.argmax(matches[:,::-1],axis=1)
                ix=np.arange(len(pos))
                err=z[ix,pos]+(level-prof[ix,pos])/((prof[ix,pos+1]-prof[ix,pos])*800)
                err[~matches.any(1)]=np.nan
                front.append([label,seed,np.nanmedian(err),np.nanmean(abs(err)),np.sum(matches.sum(1)!=1),rms(e[i]),share])
                if i==2:
                    rnd=np.random.default_rng(2938)
                    cc=ec[:,:,:,l]
                    for removed in [False,True]:
                        raw=np.delete(cc,i,0) if removed else cc
                        scores=abs(raw.mean(0))/(raw.std(0,ddof=1)+1e-6)
                        cells2=np.random.default_rng(2137).integers(0,800,(1000,80))
                        qs=np.sort(scores[np.arange(80),cells2],axis=1)[:,76]
                        d,s,_=alt if removed else full
                        cov=np.searchsorted(np.sort((abs(d)/s).ravel()),qs,side='right')/d.size
                        if not removed:base=cov
                        else:res.append([label,*np.quantile(100*(cov-base),[.05,.5,.95]),np.mean(cov<base)])
with threadpool_limits(1):
    for j in range(4):
        for k in [0,1]:
            audit(j,k)
            if j==0:
                for start,n in [(101,5),(106,5),(101,10)]:audit(j,k,start,n)
    for new,extra in [(True,False),(False,True),(True,True)]:audit(0,1,new=new,extra=extra)
save('influence','family field penalty first_seed size sample omitted member_rmse deviation_share full_rmse reduced_rmse full_mean_sd reduced_mean_sd full_q reduced_q full_cov reduced_cov delta_pp centre_pp spread_pp multiplier_pp largest_absolute_term',rows)
save('counterfactuals','family field penalty first_seed size sample omitted switch_centre switch_spread switch_multiplier coverage',swaps)
save('fronts','sample seed median_signed_shift mean_absolute_shift ambiguous_or_missing shock_rmse deviation_share',front)
save('cell_sensitivity','sample p05_pp median_pp p95_pp fraction_decreased',res)
with open('sensitivity.csv') as f:
    expected={(int(r['first_seed']),int(r['size']),int(r['penalty']),int(r['omitted_seed'])):float(r['coverage']) for r in csv.DictReader(f) if r['omitted_seed']!='all'}
for r in rows:
    if r[0]=='Buckley' and r[5]=='original':assert np.isclose(expected[r[3],r[4],r[2],r[6]],r[16])
print('All deletion identities, attribution sums and prior leave-one-out coverage checks passed')
