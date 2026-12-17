from crossed import *
from collections import Counter
from score import x,save
with open('influence.csv') as f:r=[v for v in csv.DictReader(f) if v['sample']=='original' and v['first_seed']=='41']
print(Counter(v['largest_absolute_term'] for v in r))
for key in sorted(set((v['field'],v['family'],v['penalty']) for v in r)):
    sub=[v for v in r if (v['field'],v['family'],v['penalty'])==key]
    best=max(sub,key=lambda z:abs(float(z['delta_pp'])))
    print(*key,best['omitted'],round(float(best['delta_pp']),1),best['largest_absolute_term'])
rows=[]
with threadpool_limits(1):
 for i in range(41,46):
    for j in range(41,46):
        if i!=j and 43 not in (i,j):continue
        w=np.load(f'weights/0_{i}_1.npy' if i==j else f'weights/cross_{i}_{j}.npy')
        shifts=[];rm=[];bad=0
        for loc,L in bank(0,'test'):
            z=inputs(0,x,x*0+.2,loc,L+0*x)
            y=forward(w,z,0)[0][:,0]
            true,s=reference(0,x,loc,L)
            offset=x-loc-.2*s
            rm.append(np.sqrt(np.mean((y-true[:,0])[abs(offset)<=.02]**2)))
            h=1/np.sqrt(8)
            match=np.where((y[:-1]>=h)&(y[1:]<h))[0]
            if len(match)!=1:bad+=1;continue
            pos=match[0];shifts.append(offset[pos]+(h-y[pos])/(800*(y[pos+1]-y[pos])))
        rows.append([i,j,bad,np.median(shifts),np.mean(abs(np.array(shifts))),np.mean(rm)])
        print(i,j,bad,np.round(rows[-1][3:],5))
save('crossed','hidden_seed output_seed ambiguous_or_missing median_shift mean_abs_shift mean_rmse',rows)
