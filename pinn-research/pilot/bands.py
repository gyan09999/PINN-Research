from analysis import *
def scores():
    x=(np.arange(800)+.5)/800
    rows=[]
    for case,fields in names.items():
        for k in [0,1]:
            cal=[]
            for t in [.05,.075,.1]:
                y=predict(case,k,x,t)
                ref,_=reference(case,x,t)
                cal.append(abs(y.mean(0)-ref)/(y.std(0,ddof=1)+1e-6))
            factor=np.quantile(np.concatenate(cal,axis=1),.95,axis=1)
            for t in [.15,.2]:
                ref,s=reference(case,x,t)
                near=abs(x-.5-t*s)<=.02
                y=predict(case,k,x,t)
                for j,field in enumerate(fields):
                    err=abs(y[:,j].mean(0)-ref[j])
                    width=(y[:,j].std(0,ddof=1)+1e-6)*factor[j]
                    for tag,mask in [('all',np.ones_like(near)),('shock',near),('outside',~near)]:
                        rows.append([case,field,k,t,tag,factor[j],np.mean(err[mask]<=width[mask]),2*width[mask].mean(),(2*width+40*np.maximum(err-width,0))[mask].mean()])
    with open('coverage.csv','w',newline='') as f:
        writer=csv.writer(f);writer.writerow('case field penalty time region multiplier coverage mean_width interval_score'.split());writer.writerows(rows)
if __name__=='__main__':
    with threadpool_limits(1):scores()
