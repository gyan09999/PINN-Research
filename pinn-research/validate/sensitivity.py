from score import *
from reference import reference
def examples(k,seeds,split):
    preds=[];truth=[];masks=[]
    for loc,L in bank(0,split):
        X=inputs(0,x,x*0+.2,loc,L+0*x)
        sol,s=reference(0,x,loc,L)
        preds.append(np.array([forward(np.load(f'weights/0_{i}_{k}.npy'),X,0)[0][:,0] for i in seeds]))
        truth.append(sol[:,0])
        masks.append(np.abs(x-loc-s*.2)<=.02)
    return np.array(preds)-np.array(truth)[:,None,:],np.array(masks)
def assess():
    rows=[]
    for group in [list(range(41,46)),list(range(101,106)),list(range(106,111)),list(range(101,111))]:
        for k in [0,1]:
            ec,_=examples(k,group,'cal');et,mask=examples(k,group,'test')
            z=ec[np.arange(80),:,np.random.default_rng([8021,0]).integers(0,800,80)]
            def assess_group(indices,tag):
                v=z[:,indices]
                q=np.sort(abs(v.mean(1))/(v.std(1,ddof=1)+1e-6))[76]
                t=et[:,indices,:];width=q*(t.std(1,ddof=1)+1e-6)
                e=abs(t.mean(1));rmse=np.sqrt(np.mean(e[mask].reshape(100,32)**2,axis=1))
                rows.append([group[0],len(group),k,tag,rmse.mean(),(e<=width)[mask].mean(),2*width[mask].mean(),(2*width+40*np.maximum(e-width,0))[mask].mean()])
            assess_group(np.arange(len(group)),'all')
            print(rows[-1])
            for i,seed in enumerate(group):assess_group(np.delete(np.arange(len(group)),i),str(seed))
    save('sensitivity','first_seed size penalty omitted_seed rmse coverage width interval_score',rows)
if __name__=='__main__':
    with threadpool_limits(1):assess()
