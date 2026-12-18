import csv,numpy as np
runs=list(csv.DictReader(open('runs.csv')))
fields=list(dict.fromkeys((r['family'],r['field']) for r in runs))
with open('paired.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['family','field','same_selected','entropy_lower_rmse','mean_rmse_change_pct','mean_change_excess_pp','min_change_excess_pp','max_change_excess_pp'])
 for j,l in fields:
  a,b=[[r for r in runs if (r['family'],r['field'],r['entropy'])==(j,l,k)] for k in '01']
  assert len(a)==len(b)==6 and all(r['first_seed']==s['first_seed'] for r,s in zip(a,b))
  change=np.array([100*(float(s['full_rmse'])/float(r['full_rmse'])-1) for r,s in zip(a,b)])
  diff=[float(s['excess_pct'])-float(r['excess_pct']) for r,s in zip(a,b)]
  w.writerow([j,l,sum(r['selected']==s['selected'] for r,s in zip(a,b)),sum(change<0),np.mean(change),np.mean(diff),min(diff),max(diff)])
